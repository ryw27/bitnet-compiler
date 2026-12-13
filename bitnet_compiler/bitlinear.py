from pathlib import Path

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
    # Slow path for weights that were not converted at load time.
    if weight.dtype != torch.int8:
        weight = to_ternary_int8(weight)
    result = torch.ops.bitnet_cpp.ternary_linear(x.float().contiguous(), weight.contiguous())
    return (result * scale.float()).to(dtype=x.dtype)


@bitlinear.register_fake
def _(x, weight, scale):
    return x.new_empty((*x.shape[:-1], weight.shape[0]))

