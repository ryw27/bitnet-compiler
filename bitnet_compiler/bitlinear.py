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


def show_node(node):
    val = node.meta.get("val")
    print(
        f"{node.name:14s} \n  op={node.op:13s} \n  target={str(node.target):28s} "
        f"\n  shape={getattr(val, 'shape', None)} \n  dtype={getattr(val, 'dtype', None)} "
        f"\n  args={node.args}\n\n"
    )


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


def graph_transform(org_bitnet: nn.Module) -> nn.Module:
    """Primary graph transform entry point"""
    dummy_input_ids = torch.randint(0, VOCAB_SIZE, (1, 128), dtype=torch.long)

    exported: export.ExportedProgram = export.export(
        org_bitnet, args=(dummy_input_ids,), kwargs={"use_cache": False}
    )

    gm = exported.graph_module

    for node in gm.graph.nodes:
        if node.op != "call_function" or node.target is not torch.ops.aten.linear.default:
            continue
        if get_higher_op(node) is None or get_higher_op(node) not in OP_TARGETS:
            continue

        # Trace the quantization back to its source
        raw_input = find_fake_quant_input(node)
        # Find the scale node after projection and do that too

    logger.info("Recompiling new graph")
    gm.graph.eliminate_dead_code()
    gm.graph.lint()
    gm.recompile()
    return gm


@torch.library.custom_op("bitnet::bitlinear", mutates_args=())
def bitlinear(x: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    result = torch.ops.bitnet_cpp.ternary_linear(x.float(), weight.float())
    return (result * scale.float()).to(dtype=x.dtype)


@bitlinear.register_fake
def _(x, weight, scale):
    return x.new_empty((*x.shape[:-1], weight.shape[0]))
