import torch
import torch.export as export
import torch.fx as fx
import torch.nn as nn
from loguru import logger

VOCAB_SIZE = 128256
OP_TARGETS = {
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
}
QUANT_OP_ORDER: list = [
    ("To", torch.ops.aten.to.dtype),
    ("Div", torch.ops.aten.div.Tensor),
    ("Clamp", torch.ops.aten.clamp.default),
    ("Round", torch.ops.aten.round.default),
    ("Mul", torch.ops.aten.mul.Tensor),
    ("To", torch.ops.aten.to.dtype),
    ("Mul", torch.ops.aten.mul.Tensor),
]
# avx_kernel | avx_unpacked_kernel | parallel_kernel | parallel_unpacked_kernel |
# parallel_only_kernel | parallel_only_unpacked_kernel | combined_kernel
KERNEL = "combined_kernel"
UNPACKED_KERNELS = {
    "avx_unpacked_kernel",
    "parallel_unpacked_kernel",
    "parallel_only_unpacked_kernel",
}


def prepare_weight(weight: torch.Tensor) -> torch.Tensor:
    """Match KERNEL ABI: packed uint8 [N, K/4], or unpacked int8 [N, K] in {-1,0,+1}."""
    if KERNEL in UNPACKED_KERNELS:
        return weight.to(torch.float32).round().to(torch.int8).contiguous()
    return torch.ops.bitnet_cpp.pack_weights(weight)


class KernelBitLinear(nn.Module):
    """Drop-in AutoBitLinear replacement that keeps HF forward (incl. KV-cache) intact."""

    def __init__(self, weight: torch.Tensor, weight_scale: torch.Tensor):
        super().__init__()
        with torch.no_grad():
            packed = prepare_weight(weight.detach().contiguous())
            scale = weight_scale.detach().float().reshape(-1)
            if scale.numel() != 1:
                raise ValueError(f"expected scalar weight_scale, got shape {tuple(scale.shape)}")
        self.register_buffer("weight", packed)
        self.register_buffer("scale", scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return bitlinear(x, self.weight, self.scale)


def install_kernels(model: nn.Module) -> int:
    """Replace OP_TARGETS AutoBitLinear modules in-place. Returns how many were swapped."""
    replaced = 0
    for name, mod in list(model.named_modules()):
        short = name.rsplit(".", 1)[-1]
        if short not in OP_TARGETS or not hasattr(mod, "weight") or not hasattr(mod, "weight_scale"):
            continue
        parent_name, _, child = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        setattr(parent, child, KernelBitLinear(mod.weight, mod.weight_scale))
        replaced += 1
    logger.info(
        "Installed {} KernelBitLinear modules ({}, {})",
        replaced,
        KERNEL,
        "unpacked int8" if KERNEL in UNPACKED_KERNELS else "packed uint8",
    )
    return replaced


def show_node(node):
    """Show node helper"""
    val = node.meta.get("val")
    print(
        f"{node.name:14s} \n  op={node.op:13s} \n  target={str(node.target):28s} "
        f"\n  shape={getattr(val, 'shape', None)} \n  dtype={getattr(val, 'dtype', None)} "
        f"\n  args={node.args}\n\n"
    )


@torch.library.custom_op("bitnet::bitlinear", mutates_args=())
def bitlinear(x: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Dispatch to KERNEL. Weight ABI follows KERNEL (packed uint8 or unpacked int8)."""
    result = getattr(torch.ops.bitnet_cpp, KERNEL)(x.contiguous(), weight, scale)
    return result


@bitlinear.register_fake
def _(x, weight, scale):
    """Fake op"""
    return x.new_empty((*x.shape[:-1], weight.shape[0]))


def graph_transform(org_bitnet: nn.Module) -> nn.Module:
    """Transform the model graph by replacing quant and projections with our custom op"""

    # Export the model graph with torch.export()
    dummy_input_ids = torch.randint(0, VOCAB_SIZE, (1, 128), dtype=torch.long)
    exported: export.ExportedProgram = export.export(
        org_bitnet, args=(dummy_input_ids,), kwargs={"use_cache": False}
    )
    gm = exported.graph_module

    param_map = {
        name: exported.state_dict[fqn]
        for name, fqn in exported.graph_signature.inputs_to_parameters.items()
    }

    replaced = 0
    for node in gm.graph.nodes:
        if node.op != "call_function" or node.target is not torch.ops.aten.linear.default:
            continue
        if get_higher_op(node) is None or get_higher_op(node) not in OP_TARGETS:
            continue

        # Include scaling nodes after projection
        mul_node: fx.Node = node.next
        if not (mul_node.op == "call_function" and mul_node.target is torch.ops.aten.mul.Tensor):
            logger.error('Expected aten.mul after projection "{}"', node)
            continue

        weight = node.args[1]
        scale = mul_node.args[1]
        # Trace the quantization back to its source, no need to delete since eliminate_dead_code will handle those deletions, the quant is a separate component in the graph now
        raw_input = find_fake_quant_input(node)

        with torch.no_grad():
            kernel_weight = prepare_weight(param_map[weight.name])
        buf_name = f"kernel_{weight.name}"
        gm.register_buffer(buf_name, kernel_weight)

        with gm.graph.inserting_before(mul_node):
            weight_node = gm.graph.get_attr(buf_name)
            new_node = gm.graph.call_function(
                torch.ops.bitnet.bitlinear.default,
                args=(raw_input, weight_node, scale),
            )

        mul_node.replace_all_uses_with(new_node)
        gm.graph.erase_node(mul_node)
        gm.graph.erase_node(node)
        replaced += 1

    gm.graph.eliminate_dead_code()
    gm.graph.lint()
    gm.recompile()
    logger.info(
        "Replaced {} projections with {} ({})",
        replaced,
        KERNEL,
        "unpacked int8" if KERNEL in UNPACKED_KERNELS else "packed uint8",
    )
    return gm


def get_higher_op(node: fx.Node) -> str | None:
    """Get operation name"""
    stack = node.meta.get("nn_module_stack")
    last = next(iter(reversed(stack.values())))
    return last[0].split(".")[-1]


def find_fake_quant_input(node: fx.Node) -> fx.Node:
    """
    Find the input into PyTorch's fake quantization.
    Quantization Process that Hugging Face runs, starting with tensor y:
        - y_1 = To(y): Upscale y to float32 from bfloat16
        - y_2 = max(|y_1|)
        - y_3 = Reciprocal(y_2): = 127/y_2_
        - y_4 = Multiply(y_3, x): 127x/y_3
        - y_5 = Round(y_4)
        - y_6 = Clamp(y_5): Clip to be within [-128, 127]
        - y_7 = Div (Fake Quant): Divide values by 254, division scale
        - *All of these steps occur in float32*
        - y_8 = To(y_7): Convert from float32 to bfloat.16

    * PyTorch aten.linear doesn't natively accept INT8 activations.
    * Hugging Face mimics the rounding + clamping to get accurate values, but runs the post matmul division first to feed bfloat16 into aten.linear, roughly the same output aside from precision issues, but this is a waste and inefficient.
    * This doesn't make use of addition inference

    Args:
        Node: Projection Node
    """

    def check_quant_op() -> bool:
        op = QUANT_OP_ORDER[quant_op_idx]
        if not (cur_node.op == "call_function" and cur_node.target is op[1]):
            logger.error(f'"{op[0]}" operation not found in fake quant trace back')
            return False
        return True

    cur_node = node.args[0]
    quant_op_idx = 0

    # Trace back past "to" op, converting from float32 to bfloat.16
    if not check_quant_op():
        return cur_node
    cur_node = cur_node.args[0]
    quant_op_idx += 1

    # Trace back past "div" op
    if not check_quant_op():
        return cur_node
    cur_node = cur_node.args[0]
    quant_op_idx += 1

    # Trace back past "clamp" op
    if not check_quant_op():
        return cur_node
    cur_node = cur_node.args[0]
    quant_op_idx += 1

    # Trace back past "round" op
    if not check_quant_op():
        return cur_node
    cur_node = cur_node.args[0]
    quant_op_idx += 1

    # Trace back past "multiply" op
    if not check_quant_op():
        return cur_node
    cur_node = cur_node.args[0]
    quant_op_idx += 1

    # There is no reciprocal op for some reason, meaning we are now at the initial "to" step that upscales to float32
    # We want the op before that that feeds the to, skipping another float32 cast

    if not check_quant_op():
        return cur_node
    cur_node = cur_node.args[0]
    quant_op_idx += 1

    # Check that there is an initial mul step that scales the attention/mlp output
    if not check_quant_op():
        return cur_node

    # Return the initial mul node right before HF fake quant
    return cur_node
