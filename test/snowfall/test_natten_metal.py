"""Unit tests for Stage A NATTEN2D MPS reference, 2D axial RoPE, and golden parity verifier."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from snowfall.metal import has_metal_na2d, na2d_metal_fwd
from snowfall.metal.colab_natten_golden import verify_golden_bundle
from snowfall.metal.natten_mps import (
    MPSNeighborhoodAttention2D,
    apply_axial_rope_2d,
    build_axial_rope_cos_sin_2d,
    na2d_mps_ref,
)

DEVICES = ["cpu", "mps"] if torch.backends.mps.is_available() else ["cpu"]
HAS_METAL = has_metal_na2d()


def _brute_force_na2d(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    kernel_size: tuple[int, int],
    dilation: tuple[int, int] = (1, 1),
    rpb: torch.Tensor | None = None,
) -> torch.Tensor:
    """Explicit O(H*W*kh*kw) loop reference verifying exact Hassani et al. shifted windows."""
    b, h, w, nh, d = q.shape
    kh, kw = kernel_size
    dh, dw = dilation
    rh, rw = (kh - 1) // 2, (kw - 1) // 2
    scale = d**-0.5
    out = torch.zeros_like(q, dtype=torch.float32)

    def _axis_window(pos: int, length: int, ksz: int, rad: int, dil: int) -> tuple[list[int], list[int]]:
        if dil == 1:
            start = max(0, min(pos - rad, length - ksz))
            keys = [start + o for o in range(ksz)]
            rels = [(j - pos) + (ksz - 1) for j in keys]
            return keys, rels
        mod = pos % dil
        sub_len = (length - 1 - mod) // dil + 1
        sub_p = pos // dil
        sub_start = max(0, min(sub_p - rad, sub_len - ksz))
        sub_keys = [sub_start + o for o in range(ksz)]
        keys = [mod + sk * dil for sk in sub_keys]
        rels = [(sk - sub_p) + (ksz - 1) for sk in sub_keys]
        return keys, rels

    for ih in range(h):
        h_keys, h_rels = _axis_window(ih, h, kh, rh, dh)
        for iw in range(w):
            w_keys, w_rels = _axis_window(iw, w, kw, rw, dw)
            q_vec = q[:, ih, iw].float()  # (B, Nh, D)
            k_list, v_list, b_list = [], [], []
            for jh, rjh in zip(h_keys, h_rels):
                for jw, rjw in zip(w_keys, w_rels):
                    k_list.append(k[:, jh, jw].float())
                    v_list.append(v[:, jh, jw].float())
                    if rpb is not None:
                        b_list.append(rpb[:, rjh, rjw].float())
            k_stack = torch.stack(k_list, dim=-2)  # (B, Nh, K, D)
            v_stack = torch.stack(v_list, dim=-2)
            logits = (q_vec.unsqueeze(-2) * k_stack).sum(-1) * scale
            if rpb is not None:
                logits = logits + torch.stack(b_list, dim=-1)[None, :, :]
            attn = F.softmax(logits, dim=-1)
            out[:, ih, iw] = (attn.unsqueeze(-1) * v_stack).sum(-2)
    return out.to(q.dtype)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    ("h", "w", "kernel_size", "dilation", "use_rpb"),
    [
        (7, 9, (3, 5), (1, 1), False),
        (5, 5, (5, 5), (1, 1), True),   # degenerates to exact global attention + RPB
        (9, 11, (3, 3), (2, 2), True),  # dilated shifted boundary windows + RPB
    ],
)
def test_na2d_mps_ref_matches_bruteforce_exact(
    device: str,
    h: int,
    w: int,
    kernel_size: tuple[int, int],
    dilation: tuple[int, int],
    use_rpb: bool,
) -> None:
    torch.manual_seed(123)
    dev = torch.device(device)
    q = torch.randn(2, h, w, 4, 16, device=dev, dtype=torch.float32)
    k = torch.randn(2, h, w, 4, 16, device=dev, dtype=torch.float32)
    v = torch.randn(2, h, w, 4, 16, device=dev, dtype=torch.float32)
    rpb = (
        torch.randn(4, 2 * kernel_size[0] - 1, 2 * kernel_size[1] - 1, device=dev)
        if use_rpb
        else None
    )

    actual = na2d_mps_ref(q, k, v, kernel_size=kernel_size, dilation=dilation, rpb=rpb, chunk_h=3)
    expected = _brute_force_na2d(q.cpu(), k.cpu(), v.cpu(), kernel_size, dilation, rpb.cpu() if rpb is not None else None)
    torch.testing.assert_close(actual.cpu(), expected, atol=1e-5, rtol=1e-5)

    # Chunked vs unchunked must agree to machine precision
    unchunked = na2d_mps_ref(q, k, v, kernel_size=kernel_size, dilation=dilation, rpb=rpb, chunk_h=None)
    torch.testing.assert_close(actual.cpu(), unchunked.cpu(), atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("device", DEVICES)
def test_circular_width_matches_atlas_pad_and_crop_exactly(device: str) -> None:
    torch.manual_seed(7)
    dev = torch.device(device)
    b, h, w, nh, d = 1, 8, 12, 4, 16
    kh, kw = 5, 5
    pad_w = (kw - 1) // 2

    q = torch.randn(b, h, w, nh, d, device=dev)
    k = torch.randn(b, h, w, nh, d, device=dev)
    v = torch.randn(b, h, w, nh, d, device=dev)

    fused = na2d_mps_ref(q, k, v, kernel_size=(kh, kw), circular_width=True, chunk_h=4)

    # Exact atlas.py circular pad on width (dim=2 in B,H,W,Nh,D) + non-circular na2d + crop
    def _pad_w(t: torch.Tensor) -> torch.Tensor:
        return torch.cat([t[:, :, -pad_w:], t, t[:, :, :pad_w]], dim=2)

    padded = na2d_mps_ref(_pad_w(q), _pad_w(k), _pad_w(v), kernel_size=(kh, kw), circular_width=False)
    cropped = padded[:, :, pad_w : pad_w + w]
    torch.testing.assert_close(fused.cpu(), cropped.cpu(), atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("device", DEVICES)
def test_mps_neighborhood_attention_module_state_dict_and_bf16(device: str) -> None:
    dev = torch.device(device)
    mod = MPSNeighborhoodAttention2D(
        dim=64, num_heads=4, kernel_size=(3, 3), qkv_bias=True, rel_pos_bias=False
    ).to(dev)
    assert set(mod.state_dict().keys()) == {"qkv.weight", "qkv.bias", "proj.weight", "proj.bias"}

    x_fp32 = torch.randn(1, 6, 8, 64, device=dev, dtype=torch.float32)
    y_fp32 = mod(x_fp32)
    assert y_fp32.shape == x_fp32.shape
    assert torch.isfinite(y_fp32).all()

    # bf16 execution parity on MPS/CPU
    mod_bf16 = MPSNeighborhoodAttention2D(
        dim=64, num_heads=4, kernel_size=(3, 3), qkv_bias=True, rel_pos_bias=False
    )
    mod_bf16.load_state_dict(mod.state_dict(), strict=True)
    mod_bf16 = mod_bf16.to(device=dev, dtype=torch.bfloat16)
    y_bf16 = mod_bf16(x_fp32.to(torch.bfloat16))
    assert y_bf16.dtype == torch.bfloat16
    assert (y_bf16.float() - y_fp32).abs().max().item() < 2e-2


@pytest.mark.parametrize("device", DEVICES)
def test_axial_rope_2d_preserves_norm_and_relative_shift_invariance(device: str) -> None:
    dev = torch.device(device)
    h, w, head_dim = 10, 12, 32
    cos, sin = build_axial_rope_cos_sin_2d(h, w, head_dim, theta=10000.0, device=dev)
    assert cos.shape == (h, w, head_dim)
    assert sin.shape == (h, w, head_dim)
    assert cos.device.type == dev.type

    torch.manual_seed(9)
    q = torch.randn(1, h, w, 2, head_dim, device=dev)
    k = torch.randn(1, h, w, 2, head_dim, device=dev)
    q_rot = apply_axial_rope_2d(q, cos, sin)
    k_rot = apply_axial_rope_2d(k, cos, sin)

    # Orthogonal rotation preserves vector norms
    torch.testing.assert_close(q_rot.norm(dim=-1).cpu(), q.norm(dim=-1).cpu(), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(k_rot.norm(dim=-1).cpu(), k.norm(dim=-1).cpu(), atol=1e-5, rtol=1e-5)

    # Relative shift invariance: <R(p+delta)q0, R(p)k0> is independent of base position p
    q0 = torch.randn(head_dim, device=dev)
    k0 = torch.randn(head_dim, device=dev)
    q_const = q0.view(1, 1, 1, 1, head_dim).expand(1, h, w, 1, head_dim)
    k_const = k0.view(1, 1, 1, 1, head_dim).expand(1, h, w, 1, head_dim)
    qr = apply_axial_rope_2d(q_const, cos, sin)[0, :, :, 0]
    kr = apply_axial_rope_2d(k_const, cos, sin)[0, :, :, 0]
    dot_a = (qr[2, 3] * kr[5, 7]).sum().item()
    dot_b = (qr[4, 5] * kr[7, 9]).sum().item()  # same delta = (-3, -4)
    assert dot_a == pytest.approx(dot_b, abs=1e-5)


def test_verify_golden_bundle_roundtrip() -> None:
    # Exercise verifier harness end-to-end against a CPU reference bundle
    torch.manual_seed(1)
    q = torch.randn(1, 7, 7, 2, 16)
    k = torch.randn(1, 7, 7, 2, 16)
    v = torch.randn(1, 7, 7, 2, 16)
    y = _brute_force_na2d(q, k, v, (3, 3), (1, 1))
    bundle = {
        "cases": {
            "synthetic_case": {
                "kind": "na2d",
                "dtype": "float32",
                "kernel_size": (3, 3),
                "dilation": (1, 1),
                "q": q,
                "k": k,
                "v": v,
                "y_cuda": y,
            }
        }
    }
    report_ref = verify_golden_bundle(bundle, device="cpu", backend="ref")
    assert report_ref["synthetic_case"]["passed"] == 1.0
    assert report_ref["synthetic_case"]["max_abs_err"] < 1e-5

    if HAS_METAL:
        report_metal = verify_golden_bundle(bundle, device="mps", backend="metal")
        assert report_metal["synthetic_case"]["passed"] == 1.0
        assert report_metal["synthetic_case"]["max_abs_err"] < 1e-5


@pytest.mark.skipif(not HAS_METAL, reason="Stage B Metal NATTEN2D requires Apple Silicon MPS")
@pytest.mark.parametrize(
    ("dtype", "atol"),
    [
        (torch.float32, 1e-5),
        (torch.float16, 5e-3),
        (torch.bfloat16, 5e-3),
    ],
)
@pytest.mark.parametrize(
    ("b", "h", "w", "nh", "d", "kernel_size", "dilation", "use_rpb", "circular_width"),
    [
        (2, 7, 9, 4, 16, (3, 5), (1, 1), False, False),       # non-circular shifted boundaries
        (2, 5, 5, 4, 32, (5, 5), (1, 1), True, False),        # 5x5 global attention + RPB
        (2, 9, 11, 4, 64, (3, 3), (2, 2), True, False),       # dilated (2,2) + RPB
        (1, 10, 14, 4, 72, (7, 7), (1, 1), False, True),      # circular_width (Atlas D=72)
        (1, 8, 5, 2, 48, (3, 7), (1, 2), True, True),         # circular_width with rad*dw >= W + RPB
        (1, 29, 37, 4, 64, (5, 5), (1, 1), False, False),     # CorrDiff odd cropped domain
        (1, 7, 7, 2, 256, (3, 3), (1, 1), True, False),       # MAX_HEAD_DIM = 256 (8 chunks)
    ],
)
def test_na2d_metal_matches_stage_a_ref(
    dtype: torch.dtype,
    atol: float,
    b: int,
    h: int,
    w: int,
    nh: int,
    d: int,
    kernel_size: tuple[int, int],
    dilation: tuple[int, int],
    use_rpb: bool,
    circular_width: bool,
) -> None:
    torch.manual_seed(42)
    dev = torch.device("mps")
    q = torch.randn(b, h, w, nh, d, device=dev, dtype=dtype)
    k = torch.randn(b, h, w, nh, d, device=dev, dtype=dtype)
    v = torch.randn(b, h, w, nh, d, device=dev, dtype=dtype)
    rpb = (
        torch.randn(nh, 2 * kernel_size[0] - 1, 2 * kernel_size[1] - 1, device=dev, dtype=dtype)
        if use_rpb
        else None
    )

    out_metal = na2d_metal_fwd(
        q, k, v, kernel_size=kernel_size, dilation=dilation, rpb=rpb, circular_width=circular_width
    )
    out_ref = na2d_mps_ref(
        q, k, v, kernel_size=kernel_size, dilation=dilation, rpb=rpb, circular_width=circular_width
    )
    assert out_metal.dtype == dtype
    assert out_metal.shape == q.shape
    max_abs = (out_metal.float() - out_ref.float()).abs().max().item()
    assert max_abs <= atol, f"max_abs={max_abs:.2e} > {atol:.1e} for dtype={dtype}"


@pytest.mark.skipif(not HAS_METAL, reason="Stage B Metal NATTEN2D requires Apple Silicon MPS")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_mps_neighborhood_attention_backend_dispatch(dtype: torch.dtype) -> None:
    torch.manual_seed(99)
    dev = torch.device("mps")
    x = torch.randn(1, 10, 12, 144, device=dev, dtype=dtype)

    mod_ref = MPSNeighborhoodAttention2D(
        dim=144, num_heads=2, kernel_size=(5, 5), rel_pos_bias=True, circular_width=True, backend="ref"
    ).to(device=dev, dtype=dtype)
    mod_metal = MPSNeighborhoodAttention2D(
        dim=144, num_heads=2, kernel_size=(5, 5), rel_pos_bias=True, circular_width=True, backend="metal"
    ).to(device=dev, dtype=dtype)
    mod_auto = MPSNeighborhoodAttention2D(
        dim=144, num_heads=2, kernel_size=(5, 5), rel_pos_bias=True, circular_width=True, backend="auto"
    ).to(device=dev, dtype=dtype)

    with torch.no_grad():
        mod_ref.rpb.normal_(0.0, 0.2)
    mod_metal.load_state_dict(mod_ref.state_dict(), strict=True)
    mod_auto.load_state_dict(mod_ref.state_dict(), strict=True)

    with torch.no_grad():
        y_ref = mod_ref(x)
        y_metal = mod_metal(x)
        y_auto = mod_auto(x)

    tol = 1e-5 if dtype == torch.float32 else 5e-3
    assert (y_metal.float() - y_ref.float()).abs().max().item() <= tol
    assert (y_auto.float() - y_metal.float()).abs().max().item() == 0.0


@pytest.mark.skipif(not HAS_METAL, reason="Stage B Metal NATTEN2D requires Apple Silicon MPS")
def test_na2d_metal_peak_memory_reduction_atlas_shape() -> None:
    torch.manual_seed(0)
    dev = torch.device("mps")
    q = torch.randn(1, 46, 90, 16, 72, device=dev, dtype=torch.bfloat16)
    k = torch.randn(1, 46, 90, 16, 72, device=dev, dtype=torch.bfloat16)
    v = torch.randn(1, 46, 90, 16, 72, device=dev, dtype=torch.bfloat16)
    torch.mps.synchronize()
    base_mem = torch.mps.current_allocated_memory()

    # Stage B allocates only the output tensor (~9.5 MB) with zero intermediate K_win/V_win
    out_b = na2d_metal_fwd(q, k, v, kernel_size=(7, 7), circular_width=True)
    torch.mps.synchronize()
    mem_b = torch.mps.current_allocated_memory() - base_mem
    assert out_b.shape == q.shape
    expected_out_bytes = q.numel() * q.element_size()
    # Allow tiny constant overhead for cached params/dummy_rpb buffers
    assert mem_b <= expected_out_bytes + 64 * 1024
    del out_b
    torch.mps.synchronize()
