from collections.abc import Callable
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer

# Fast test, k_proj/v_proj, gate_proj/up_proj, down_proj, q_proj/o_proj
SHAPES = [(1, 64, 256), (1, 640, 2560), (1, 6912, 2560), (17, 2560, 6912), (128, 2560, 2560)]

REPO_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = REPO_ROOT / "models" / "bitnet-b1.58-2B-4T"


def _weight_for_kernel(w: torch.Tensor, is_packed: bool) -> torch.Tensor:
    if is_packed:
        return torch.ops.bitnet_cpp.pack_weights(w.to(torch.bfloat16))
    return w.contiguous()


def reference(x: torch.Tensor, w: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """fp32 BitLinear: ActQuant(x) @ W^T * scale, then cast to bf16."""
    x_f = x.float()
    inv = 127.0 / x_f.abs().amax(dim=-1, keepdim=True).clamp(min=1e-5)
    x_q = (x_f * inv).round().clamp(-128, 127)
    return ((x_q @ w.float().T) / inv * scale).to(torch.bfloat16)


# Second bool is packed or not
def test_kernel(kernels: list[tuple[Callable, bool]]):
    """Test corectness of each kernel against the BitLinear reference."""
    torch.manual_seed(0)
    scale = torch.tensor([0.37], dtype=torch.float32)

    for M, N, K in SHAPES:
        x = torch.randn(M, K, dtype=torch.bfloat16)
        w = torch.randint(-1, 2, (N, K), dtype=torch.int8)
        y_ref = reference(x, w, scale)

        for kernel, is_packed in kernels:
            w_in = _weight_for_kernel(w, is_packed)
            y_out = kernel(x.contiguous(), w_in, scale)
            assert torch.allclose(y_out, y_ref, rtol=1.6e-2, atol=1e-2), (
                f"{kernel}: shape ({M},{N},{K})"
            )

    # 3D activations (batch, seq, K) — what the model actually feeds linears
    x3 = torch.randn(2, 17, 2560, dtype=torch.bfloat16)
    w3 = torch.randint(-1, 2, (640, 2560), dtype=torch.int8)
    y3_ref = reference(x3, w3, scale)
    for kernel, is_packed in kernels:
        y3 = kernel(x3.contiguous(), _weight_for_kernel(w3, is_packed), scale)
        assert torch.allclose(y3, y3_ref, rtol=1.6e-2, atol=1e-2), f"{kernel}: 3D input"

    # All-zero row — absmax clamp / NaN guard
    x0 = torch.zeros(1, 2560, dtype=torch.bfloat16)
    w0 = torch.randint(-1, 2, (640, 2560), dtype=torch.int8)
    y0 = torch.zeros(1, 640, dtype=torch.bfloat16)
    for kernel, is_packed in kernels:
        assert torch.allclose(kernel(x0, _weight_for_kernel(w0, is_packed), scale), y0, atol=0), (
            f"{kernel}: all-zero input"
        )

    print(f"[pass] kernel_test  {len(SHAPES)} shapes × {len(kernels)} kernels (+ 3d, zero-row)")


# Inference mode runs functions as pure inference w/o autograd
@torch.inference_mode()
def test_e2e(base_model: nn.Module, compiled: nn.Module) -> None:
    """Compare FX-compiled model against HF Eager on a fixed natural-language prompt."""
    # TODO: Maybe do one by one so that we don't have both models in memory?
    PROMPT = "The capital of France is"
    GEN_TOKENS = 16
    COS_MIN = 0.999
    TIE_EPS = 0.5  # bf16 near-tie on large logits (~magnitude 20+)

    # Tokenize prompt
    ids = AutoTokenizer.from_pretrained(MODEL_DIR)(PROMPT, return_tensors="pt").input_ids
    # Keep a single shared transcript so a near-tie can't fork the two sequences
    cur = ids.clone()
    min_cos, max_err = 1.0, 0.0
    exact_matches = 0

    for step in range(GEN_TOKENS):
        y_ref = base_model(cur, use_cache=False).logits[:, -1, :].float()
        y_out = compiled(cur, use_cache=False).logits[:, -1, :].float()
        cos = F.cosine_similarity(y_ref, y_out, dim=-1).item()
        err = (y_ref - y_out).abs().max().item()
        min_cos, max_err = min(min_cos, cos), max(max_err, err)
        # Hard cosine gate on the prompt only (later steps accumulate bf16 drift)
        if step == 0:
            assert cos > COS_MIN, f"prompt cosine {cos} <= {COS_MIN} (max_abs={err})"

        next_ref = y_ref.argmax(-1, keepdim=True)
        next_out = y_out.argmax(-1, keepdim=True)
        if torch.equal(next_ref, next_out):
            exact_matches += 1
            nxt = next_ref
        else:
            # bf16 near-tie: both models rank the two tokens within TIE_EPS
            a, b = next_ref.item(), next_out.item()
            tie = (
                abs(y_ref[0, a] - y_ref[0, b]) < TIE_EPS
                and abs(y_out[0, a] - y_out[0, b]) < TIE_EPS
            )
            assert tie, (
                f"step {step}: greedy mismatch ref={a} out={b} "
                f"(ref Δ={abs(y_ref[0, a] - y_ref[0, b]):.4g}, "
                f"out Δ={abs(y_out[0, a] - y_out[0, b]):.4g})"
            )
            nxt = next_ref  # continue from Eager's choice so paths stay aligned
        cur = torch.cat([cur, nxt], dim=-1)

    print(
        f"[pass] e2e_test     prompt_cos>{COS_MIN}  "
        f"min_cos={min_cos:.6f}  max_abs={max_err:.4g}  "
        f"greedy_exact={exact_matches}/{GEN_TOKENS}"
    )
