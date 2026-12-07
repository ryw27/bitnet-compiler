import torch
import torch.fx as fx
import torch.nn as nn
from torch.export import export

OP_TARGETS = {
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
}
VOCAB_SIZE = 128256


def get_higher_op(node: fx.Node) -> str | None:
    """Get operation name"""
    stack = node.meta.get("nn_module_stack")
    last = next(iter(reversed(stack.values())))
    return last[0].split(".")[-1]


def inspect_node_and_inputs(node: fx.Node, depth: int = 2) -> None:
    val = node.meta["val"]
    shape = getattr(val, "shape", None)
    dtype = getattr(val, "dtype", None)
    print(
        f"  node={node.name} | op={node.op} | target={node.target} | shape={shape} | dtype={dtype}"
    )

    if depth <= 0:
        return
    for arg in node.args:
        if isinstance(arg, fx.Node):
            inspect_node_and_inputs(arg, depth=depth - 1)


def graph_transform(org_bitnet: nn.Module) -> nn.Module:
    """Primary graph transform entry point"""
    dummy_input_ids = torch.randint(0, VOCAB_SIZE, (1, 128), dtype=torch.long)

    exported = export(org_bitnet, args=(dummy_input_ids,), kwargs={"use_cache": False})
    gm = exported.graph_module

    for i, node in enumerate(gm.graph.nodes):
        if node.op == "call_function" and node.target is torch.ops.aten.linear.default:
            print("=== Found linear node ===")
            inspect_node_and_inputs(node, depth=0)
            print("  -- Input activation chain --")
            if isinstance(node.args[0], fx.Node):
                inspect_node_and_inputs(node.args[0], depth=3)
            # break
        # if node.op != "call_function":
        #     continue
        # if node.op != "call_function" or node.target is not torch.ops.aten.linear.default:
        #     continue
        # print(node.args)
        # print(i)
        # # Replace projections only
        # if i == 219 or i == 220:
        #     print(node.args)
        #     break
        # else:
        #     continue
        # if get_higher_op(node) not in OP_TARGETS:
        #     continue
        #
        # # Replace projection with custom op
        # print(node.args)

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
