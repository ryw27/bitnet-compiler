import os
from functools import cache
from pathlib import Path

import click
import torch
from transformers import BitNetForCausalLM

from bitnet_compiler import load_bitnet_ops
from bitnet_compiler.compiler import KERNEL, PACKED_KERNELS, UNPACKED_KERNELS, compile_model
from tests.bench_correctness import test_e2e, test_kernel
from tests.bench_perf import perf_e2e, perf_kernel

# Disable Triton warning
os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "0")

REPO_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = REPO_ROOT / "models" / "bitnet-b1.58-2B-4T"


@cache
def load_kernels():
    load_bitnet_ops()
    return [
        (getattr(torch.ops.bitnet_cpp, name), packed)
        for names, packed in ((PACKED_KERNELS, True), (UNPACKED_KERNELS, False))
        for name in names
    ]


@cache
def load_models(kernel: str = KERNEL):
    load_bitnet_ops()
    base_model = BitNetForCausalLM.from_pretrained(
        MODEL_DIR, torch_dtype=torch.bfloat16, device_map="cpu"
    ).eval()
    compiled = compile_model(base_model, kernel=kernel)
    return (base_model, compiled)


SUITES = {
    "kernel_test": lambda: test_kernel(load_kernels()),
    "kernel_perf": lambda: perf_kernel(load_kernels()),
    "e2e_test": lambda: test_e2e(*load_models()),
    "e2e_perf": lambda: perf_e2e(load_models()[1], load_kernels()),
}


@click.command()
@click.argument("targets", nargs=-1, type=click.Choice(list(SUITES)))
def run_tests(targets: list[str]):
    for name in (targets or list(SUITES)):
        print(f"[run]  {name}")
        SUITES[name]()
    print(f"[done] {len(targets)} suite(s)")


if __name__ == "__main__":
    run_tests()
