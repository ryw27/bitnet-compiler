"""Numerical checks across kernels (+ optional HF ActQuant baseline).

Exits non-zero on failure. Fast enough to run before every full bench.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers.integrations.bitnet import ActQuant

from bitnet_compiler.compiler import UNPACKED_KERNELS

LAYER_SHAPES = {
    "q/o_proj": (2560, 2560),
    "k/v_proj": (2560, 640),
    "gate/up_proj": (2560, 6912),
    "down_proj": (6912, 2560),
}

PACKED = (
    "avx_kernel",
    "parallel_kernel",
    "parallel_only_kernel",
    "combined_kernel",
)
UNPACKED = (
    "avx_unpacked_kernel",
    "parallel_unpacked_kernel",
    "parallel_only_unpacked_kernel",
)


def load_kernel():
    library_dir = Path(__file__).resolve().parents[1] / "build"
    libraries = sorted(library_dir.glob("bitnet_ops*.so"))
    if not libraries:
        raise ImportError("bitnet_ops*.so not found under build/")
    torch.ops.load_library(str(libraries[0]))


def pack(weights):
    return torch.ops.bitnet_cpp.pack_weights(weights.to(torch.bfloat16).contiguous())


def to_unpacked(weights):
    return weights.round().to(torch.int8).contiguous()


def call(name, x, w_arg, scale):
    return getattr(torch.ops.bitnet_cpp, name)(x, w_arg, scale)


@torch.inference_mode()
def main() -> int:
    torch.manual_seed(0)
    torch.set_num_threads(4)
    load_kernel()
    scale = torch.tensor(1.0)
    failures = 0

    print("=== packed kernels vs avx_kernel (exact) ===")
    for rows in (1, 8):
        for layer, (n_in, n_out) in LAYER_SHAPES.items():
            x = torch.randn(rows, n_in, dtype=torch.bfloat16)
            w = torch.randint(-1, 2, (n_out, n_in), dtype=torch.float32)
            packed = pack(w)
            ref = call("avx_kernel", x, packed, scale)
            for name in PACKED:
                if name == "avx_kernel":
                    continue
                out = call(name, x, packed, scale)
                try:
                    torch.testing.assert_close(out, ref, rtol=0, atol=0)
                    print(f"  OK  {name:<28} {layer} M={rows}")
                except AssertionError as exc:
                    failures += 1
                    print(f"  FAIL {name:<28} {layer} M={rows}: {exc}")

    print("=== unpacked kernels vs avx_unpacked (exact) ===")
    for rows in (1, 8):
        for layer, (n_in, n_out) in LAYER_SHAPES.items():
            x = torch.randn(rows, n_in, dtype=torch.bfloat16)
            w = torch.randint(-1, 2, (n_out, n_in), dtype=torch.float32)
            uw = to_unpacked(w)
            ref = call("avx_unpacked_kernel", x, uw, scale)
            for name in UNPACKED:
                if name == "avx_unpacked_kernel":
                    continue
                out = call(name, x, uw, scale)
                try:
                    torch.testing.assert_close(out, ref, rtol=0, atol=0)
                    print(f"  OK  {name:<28} {layer} M={rows}")
                except AssertionError as exc:
                    failures += 1
                    print(f"  FAIL {name:<28} {layer} M={rows}: {exc}")

    print("=== packed combined vs ActQuant+bf16 linear (loose) ===")
    # Ternary int path ≠ dense bf16; check finite + same shape, and that
    # packed/unpacked agree after going through our kernels.
    for layer, (n_in, n_out) in list(LAYER_SHAPES.items())[:2]:
        x = torch.randn(1, n_in, dtype=torch.bfloat16)
        w = torch.randint(-1, 2, (n_out, n_in), dtype=torch.float32)
        packed = pack(w)
        uw = to_unpacked(w)
        y_p = call("combined_kernel", x, packed, scale)
        y_u = call("parallel_unpacked_kernel", x, uw, scale)
        try:
            torch.testing.assert_close(y_p, y_u, rtol=0, atol=0)
            print(f"  OK  packed==unpacked parallel  {layer}")
        except AssertionError as exc:
            failures += 1
            print(f"  FAIL packed==unpacked {layer}: {exc}")
        y_aq = F.linear(ActQuant.apply(x), w.to(torch.bfloat16)) * scale
        if not torch.isfinite(y_p).all() or y_p.shape != y_aq.shape:
            failures += 1
            print(f"  FAIL finite/shape vs ActQuant path {layer}")
        else:
            # Cosine similarity — dense ActQuant≠ternary exact, but should correlate.
            a = y_p.float().flatten()
            b = y_aq.float().flatten()
            cos = torch.nn.functional.cosine_similarity(a, b, dim=0).item()
            print(f"  info cosine(combined, ActQuant+linear) {layer}: {cos:.4f}")
            if cos < 0.5:
                failures += 1
                print(f"  FAIL low cosine {layer}")

    if failures:
        print(f"\nCORRECTNESS FAILED: {failures} checks")
        return 1
    print("\nCORRECTNESS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
