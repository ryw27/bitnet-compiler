"""Flagship-only workload for perf stat (not latency tables)."""

import argparse
import time

import torch

from bitnet_compiler.compiler import KERNEL
from bench.kernel import call_kernel, load_kernel, make_inputs, weight_for


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--iters", type=int, default=200)
    args = p.parse_args()

    torch.set_num_threads(4)
    load_kernel()
    print(f"perf_probe flagship={KERNEL} iters={args.iters}")

    for rows in (1, 128):
        x, w, scale = make_inputs(6912, 2560, rows)  # down_proj
        w_arg, _ = weight_for(KERNEL, w)
        for _ in range(5):
            call_kernel(KERNEL, x, w_arg, scale)
        t0 = time.perf_counter()
        for _ in range(args.iters):
            call_kernel(KERNEL, x, w_arg, scale)
        dt = time.perf_counter() - t0
        print(f"M={rows} wall_s={dt:.3f} per_call_ms={dt / args.iters * 1000:.3f}")


if __name__ == "__main__":
    main()
