import torch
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


@torch.library.custom_op("bitnet::bitlinear", mutates_args=())
def bitlinear(x: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    result = torch.ops.bitnet_cpp.ternary_linear(x.float(), weight.float())
    return (result * scale.float()).to(dtype=x.dtype)


@bitlinear.register_fake
def _(x, weight, scale):
    return x.new_empty((*x.shape[:-1], weight.shape[0]))
