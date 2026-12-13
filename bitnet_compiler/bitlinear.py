from pathlib import Path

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


<<<<<<< HEAD
def load_native_ops() -> None:
    library_dir = Path(__file__).resolve().parents[1] / "build"
    libraries = sorted(library_dir.glob("bitnet_ops*.so"))
    if not libraries:
        raise ImportError(
            f"Native BitNet ops not found in {library_dir}; build with "
            "`cmake -S . -B build && cmake --build build --target bitnet_ops`"
        )
    if len(libraries) > 1:
        raise ImportError(f"Multiple native BitNet ops found in {library_dir}: {libraries}")
    torch.ops.load_library(str(libraries[0]))


# Registers torch.ops.bitnet_cpp.* (TORCH_LIBRARY in cpp/src/ternary_kernel.cpp).
load_native_ops()


def graph_transform(org_bitnet: nn.Module) -> nn.Module:
    dummy_input_ids = torch.randint(0, VOCAB_SIZE, (1, 128), dtype=torch.long)

    exported = export(org_bitnet, args=(dummy_input_ids,), kwargs={"use_cache": False})
    gm = exported.graph_module

    # projections = 0
    for _, node in enumerate(gm.graph.nodes):
        # print(node)
        if node.op == "call_function" and node.target is torch.ops.aten.linear.default:
            print("Name:", node.name)
            print(node.target)
            print(node.type)
            print("Args:", node.args)
            print("nn_module_stack:", node.meta.get("nn_module_stack"))
            break
        # if i == 10:
        #     break
        # print(f"========{i}=======")
        # print(f"1: {p.name}")
        # print(f"2: {p.op}")
        # print(f"3: {p.target}")
        # print(f"4: {p.type}")
        # print(f"========{i}=======")
        #
        # if i == 10:
        #     break

    gm.graph.lint()
    gm.recompile()
    return gm
=======
def show_node(node):
    """Show node helper"""
    val = node.meta.get("val")
    print(
        f"{node.name:14s} \n  op={node.op:13s} \n  target={str(node.target):28s} "
        f"\n  shape={getattr(val, 'shape', None)} \n  dtype={getattr(val, 'dtype', None)} "
        f"\n  args={node.args}\n\n"
    )
>>>>>>> main


def to_ternary_int8(weight: torch.Tensor) -> torch.Tensor:
    """Convert -1/0/1 weights of any dtype to the int8 that ternary_linear takes.

    Call this once per layer, at load time: it reads every weight twice.
    """
    ternary = weight.to(torch.int8).contiguous()
    if not (torch.equal(ternary.to(weight.dtype), weight) and (ternary.abs() <= 1).all()):
        raise ValueError("weights must be ternary (-1, 0, 1)")
    return ternary


@torch.library.custom_op("bitnet::bitlinear", mutates_args=())
def bitlinear(x: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Register custom kernel"""
    result = torch.ops.bitnet_cpp.kernel(x.float(), weight.float())
    return (result * scale.float()).to(dtype=x.dtype)


@bitlinear.register_fake
def _(x, weight, scale):
    """Fake op"""
    return x.new_empty((*x.shape[:-1], weight.shape[0]))


def pack_projection_weights(model: nn.Module) -> int:
    """Go through all model parameters that we want to edit and repoint them to our custom packed weights"""
    packed = 0
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "proj" not in name:
                continue
            # Get the packed tensor using our packer
            out = torch.ops.bitnet_cpp.pack_weights(param)
            if out.shape != param.shape or out.dtype != param.dtype:
                raise RuntimeError(
                    f"Packer failed on {name}, got {tuple(out.shape)} {out.dtype}\nexpected {tuple(param.shape)}, {param.dtype}"
                )
            # Repoint the param to our packed weights
            param.copy_(out)
            packed += 1
    logger.info("Packed {} projection weights via bitnet_cpp.pack_weights", packed)
    return packed


def graph_transform(org_bitnet: nn.Module) -> nn.Module:
    """Transform the model graph by replacing quant and projections with our custom op"""

    # Export the model graph with torch.export()
    dummy_input_ids = torch.randint(0, VOCAB_SIZE, (1, 128), dtype=torch.long)
    exported: export.ExportedProgram = export.export(
        org_bitnet, args=(dummy_input_ids,), kwargs={"use_cache": False}
    )
    gm = exported.graph_module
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
        with gm.graph.inserting_before(mul_node):
            new_node = gm.graph.call_function(
                torch.ops.bitnet.bitlinear.default,
                args=(raw_input, weight, scale),
            )

        mul_node.replace_all_uses_with(new_node)
        gm.graph.erase_node(mul_node)
        gm.graph.erase_node(node)
        replaced += 1

    gm.graph.eliminate_dead_code()
    gm.graph.lint()
    gm.recompile()
    logger.info("Replaced {} projections with bitnet.bitlinear", replaced)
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
