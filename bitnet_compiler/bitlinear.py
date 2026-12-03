import types
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from transformers.integrations.bitnet import ActQuant, AutoBitLinear

DTYPE = torch.bfloat16
# Length of the example input used for tracing. Must be at least 2, or export may fix the
# sequence length instead of keeping it dynamic.
EXAMPLE_LENGTH = 8


class FrontendError(Exception):
    pass


def synthetic_prompt(bos: int, length: int) -> list[int]:
    """BOS followed by consecutive token IDs from 1000. The values don't matter, only the length."""
    return [bos] + list(range(1000, 1000 + length - 1))


@torch.library.custom_op("bitnet::bitlinear", mutates_args=())
def bitlinear(x: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Near one-to-one implementation of AutoBitLinear.forward."""
    return F.linear(ActQuant.apply(x), weight) * scale


@bitlinear.register_fake
def _(x, weight, scale):
    return x.new_empty((*x.shape[:-1], weight.shape[0]))


def _bitlinear_forward(self, input):
    return torch.ops.bitnet.bitlinear(input, self.weight, self.weight_scale)


def swap_bitlinear(model) -> int:
    """Route every AutoBitLinear through bitnet::bitlinear. Returns the number swapped.

    Modifies the model in place. All layers are checked before any are changed.
    The checks are preconditions of the swap, not validation: the op only
    supports layers without a bias, rms_norm or online quantization.
    """
    layers = [(name, m) for name, m in model.named_modules() if isinstance(m, AutoBitLinear)]

    for name, m in layers:
        if m.bias is not None:
            raise FrontendError(f"{name} has a bias, which bitnet::bitlinear does not support")
        if m.rms_norm is not None:
            raise FrontendError(f"{name} has an rms_norm, which bitnet::bitlinear does not support")
        if m.online_quant:
            raise FrontendError(
                f"{name} uses online_quant, which bitnet::bitlinear does not support"
            )

    for _, m in layers:
        m.forward = types.MethodType(_bitlinear_forward, m)
    return len(layers)


class LogitsOnly(torch.nn.Module):
    """Gives export two tensor inputs and one tensor output: the logits."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask):
        return self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
            return_dict=False,
        )[0]


def export_model(model, example_ids: list[int]) -> torch.export.ExportedProgram:
    """Export the model for batch size 1 and any sequence length.

    The example only starts the trace; the sequence dimension is exported as dynamic.
    """
    input_ids = torch.tensor([example_ids], dtype=torch.long)
    attention_mask = torch.ones_like(input_ids)
    seq = torch.export.Dim.AUTO
    with torch.no_grad():
        return torch.export.export(
            LogitsOnly(model),
            (input_ids, attention_mask),
            dynamic_shapes={"input_ids": {1: seq}, "attention_mask": {1: seq}},
            strict=False,
        )


@dataclass
class FrontendResult:
    program: torch.export.ExportedProgram
    prompts: list[list[int]]
    references: list[torch.Tensor]  # logits from the original model, one per prompt


# Validation?
PROMPT_LENGTHS = (2, 3, 5, 8, 32, 128)


def validation_prompts(bos: int) -> list[list[int]]:
    return [synthetic_prompt(bos, n) for n in PROMPT_LENGTHS]


def capture_references(model, prompts: list[list[int]]) -> list[torch.Tensor]:
    if model.training:
        raise ValueError("capture_references requires a model in eval mode")

    references = []
    with torch.no_grad():
        for prompt in prompts:
            input_ids = torch.tensor([prompt], dtype=torch.long)
            outputs = model(
                input_ids=input_ids,
                use_cache=False,
                return_dict=True,
            )
            references.append(outputs.logits.clone())
    return references


def _op_name(target) -> str:
    """'namespace::op' for registered ops, e.g. 'aten::linear' or 'bitnet::bitlinear'."""
    schema = getattr(target, "_schema", None)
    return schema.name if schema is not None else str(target)


def validate_graph(
    program: torch.export.ExportedProgram,
    swap_count: int,
    expected_swaps: int,
    expected_ops: dict[str, int],
) -> None:
    """Checks G1 and G2."""
    if swap_count != expected_swaps:
        raise FrontendError(f"G1: swaps replaced {swap_count} layers, expected {expected_swaps}")

    names = [_op_name(n.target) for n in program.graph.nodes if n.op == "call_function"]
    for op, expected in expected_ops.items():
        found = names.count(op)
        if found != expected:
            raise FrontendError(f"G2: graph has {found} {op} nodes, expected {expected}")


def validate_logits(
    program: torch.export.ExportedProgram,
    prompts: list[list[int]],
    references: list[torch.Tensor],
    vocab_size: int,
) -> None:
    """Checks N1 and N2: run the exported graph and compare with the original model."""
    if len(prompts) != len(references):
        raise ValueError(f"{len(prompts)} prompts but {len(references)} references")

    module = program.module()
    with torch.no_grad():
        for prompt, reference in zip(prompts, references):
            n = len(prompt)
            input_ids = torch.tensor([prompt], dtype=torch.long)
            logits = module(input_ids, torch.ones_like(input_ids))

            expected = [1, n, vocab_size]
            if list(logits.shape) != expected:
                raise FrontendError(
                    f"N2: length {n}: logits shape {list(logits.shape)}, expected {expected}"
                )
            if logits.shape != reference.shape:
                raise FrontendError(
                    f"N1: length {n}: reference shape {list(reference.shape)} does not match logits {expected}"
                )
            if not torch.equal(logits, reference):
                diff = (logits.float() - reference.float()).abs().max().item()
                raise FrontendError(
                    f"N1: length {n}: logits differ from reference (max abs diff {diff})"
                )


# def validate(
#     program: torch.export.ExportedProgram,
#     spec: ModelSpec,
#     swap_count: int,
#     prompts: list[list[int]],
#     references: list[torch.Tensor],
#     vocab_size: int,
# ) -> None:
#     """Run every check. Raises FrontendError on the first failure."""
#     validate_graph(program, swap_count, spec.expected_swaps, spec.expected_ops)
#     validate_logits(program, prompts, references, vocab_size)
