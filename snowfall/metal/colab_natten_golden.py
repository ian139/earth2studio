"""Self-contained Colab CUDA golden-tensor generator & local M5 Ultra MPS parity verifier.

Usage on Google Colab (CUDA GPU with `natten` installed):
    pip install natten
    python colab_natten_golden.py --generate natten_golden.pt

Usage locally on Apple M5 Ultra (MPS) after downloading `natten_golden.pt`:
    uv run python -m snowfall.metal.colab_natten_golden --verify snowfall/data/natten_golden.pt
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

PARITY_LIMITS: dict[str, tuple[float, float]] = {
    "float32": (1e-5, 1e-5),    # (max_abs_err, rel_l2_err)
    "bfloat16": (5e-3, 5e-3),   # bf16 eps = 2^-7 = 7.81e-3
    "float16": (5e-3, 2e-3),
}


def _make_axial_rope(h: int, w: int, head_dim: int, theta: float, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    axis_dim = head_dim // 2
    inv_freq = 1.0 / (theta ** (torch.arange(0, axis_dim, 2, device=device, dtype=torch.float32) / axis_dim))
    ang_h = torch.outer(torch.arange(h, device=device, dtype=torch.float32), inv_freq)
    ang_w = torch.outer(torch.arange(w, device=device, dtype=torch.float32), inv_freq)
    emb_h = torch.cat([ang_h, ang_h], dim=-1)[:, None, :].expand(h, w, axis_dim)
    emb_w = torch.cat([ang_w, ang_w], dim=-1)[None, :, :].expand(h, w, axis_dim)
    emb = torch.cat([emb_h, emb_w], dim=-1)
    return emb.cos(), emb.sin()


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    xh, xw = x.chunk(2, dim=-1)
    h1, h2 = xh.chunk(2, dim=-1)
    w1, w2 = xw.chunk(2, dim=-1)
    rot = torch.cat([-h2, h1, -w2, w1], dim=-1)
    return x * cos[None, :, :, None, :].to(x.dtype) + rot * sin[None, :, :, None, :].to(x.dtype)


def generate_golden_cuda(out_path: Path | str, seed: int = 2026) -> Path:
    """Run CUDA `natten` reference cases on Colab/Unity and save golden tensors to disk."""
    import natten
    from natten import NeighborhoodAttention2D
    from natten.functional import na2d

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required to generate CUDA golden references")

    device = torch.device("cuda")
    torch.manual_seed(seed)
    cases: dict[str, dict[str, Any]] = {}

    # Case 1 & 2: Atlas NeighborhoodAttention2D (non-circular fp32 & bf16)
    for dtype_name, dtype in (("float32", torch.float32), ("bfloat16", torch.bfloat16)):
        torch.manual_seed(seed)
        x = torch.randn(1, 46, 90, 1152, device=device, dtype=dtype)
        mod = NeighborhoodAttention2D(1152, num_heads=16, kernel_size=(7, 7), qkv_bias=True).to(device=device, dtype=dtype).eval()
        with torch.no_grad():
            y = mod(x)
        cases[f"atlas_non_circular_{dtype_name}"] = {
            "kind": "module",
            "dtype": dtype_name,
            "dim": 1152,
            "num_heads": 16,
            "kernel_size": (7, 7),
            "dilation": (1, 1),
            "circular_width": False,
            "x": x.cpu(),
            "state_dict": {k: v.cpu() for k, v in mod.state_dict().items()},
            "y_cuda": y.cpu(),
        }

    # Case 3: Atlas circular E/W padding + center crop (exact atlas.py NattenAttention contract)
    torch.manual_seed(seed + 1)
    x_circ = torch.randn(1, 46, 90, 1152, device=device, dtype=torch.float32)
    mod_circ = NeighborhoodAttention2D(1152, num_heads=16, kernel_size=(7, 7), qkv_bias=True).to(device=device).eval()
    pad_w = (7 - 1) // 2
    with torch.no_grad():
        x_pad = F.pad(x_circ, (0, 0, pad_w, pad_w, 0, 0), mode="circular")
        y_circ = F.pad(mod_circ(x_pad), (0, 0, -pad_w, -pad_w, 0, 0))
    cases["atlas_circular_w_float32"] = {
        "kind": "module",
        "dtype": "float32",
        "dim": 1152,
        "num_heads": 16,
        "kernel_size": (7, 7),
        "dilation": (1, 1),
        "circular_width": True,
        "x": x_circ.cpu(),
        "state_dict": {k: v.cpu() for k, v in mod_circ.state_dict().items()},
        "y_cuda": y_circ.cpu(),
    }

    # Case 4: CorrDiff dilated na2d + 2D axial RoPE (64x64 latent, k=7, d=2)
    torch.manual_seed(seed + 2)
    q = torch.randn(1, 64, 64, 16, 64, device=device, dtype=torch.float32)
    k = torch.randn(1, 64, 64, 16, 64, device=device, dtype=torch.float32)
    v = torch.randn(1, 64, 64, 16, 64, device=device, dtype=torch.float32)
    cos, sin = _make_axial_rope(64, 64, 64, 10000.0, device)
    with torch.no_grad():
        y_cd = na2d(_apply_rope(q, cos, sin), _apply_rope(k, cos, sin), v, kernel_size=(7, 7), dilation=(2, 2))
    cases["corrdiff_dilated_rope_float32"] = {
        "kind": "na2d_rope",
        "dtype": "float32",
        "kernel_size": (7, 7),
        "dilation": (2, 2),
        "rope_theta": 10000.0,
        "q": q.cpu(),
        "k": k.cpu(),
        "v": v.cpu(),
        "y_cuda": y_cd.cpu(),
    }

    # Case 5: CorrDiff odd cropped domain via dit_bound_to (29x37 latent, k=5, d=1)
    torch.manual_seed(seed + 3)
    q_odd = torch.randn(1, 29, 37, 8, 64, device=device, dtype=torch.float32)
    k_odd = torch.randn(1, 29, 37, 8, 64, device=device, dtype=torch.float32)
    v_odd = torch.randn(1, 29, 37, 8, 64, device=device, dtype=torch.float32)
    with torch.no_grad():
        y_odd = na2d(q_odd, k_odd, v_odd, kernel_size=(5, 5), dilation=(1, 1))
    cases["corrdiff_cropped_odd_float32"] = {
        "kind": "na2d",
        "dtype": "float32",
        "kernel_size": (5, 5),
        "dilation": (1, 1),
        "q": q_odd.cpu(),
        "k": k_odd.cpu(),
        "v": v_odd.cpu(),
        "y_cuda": y_odd.cpu(),
    }

    bundle = {
        "meta": {
            "torch_version": torch.__version__,
            "natten_version": getattr(natten, "__version__", "unknown"),
            "cuda_device": torch.cuda.get_device_name(0),
            "seed": seed,
        },
        "cases": cases,
    }
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    torch.save(bundle, dest)
    print(f"Saved {len(cases)} CUDA golden cases to {dest} ({bundle['meta']})")
    return dest


def verify_golden_bundle(
    bundle: dict[str, Any],
    *,
    device: torch.device | str | None = None,
    backend: str = "auto",
) -> dict[str, dict[str, float]]:
    """Verify Stage A (`ref`) or Stage B (`metal`) NATTEN2D against CUDA golden outputs."""
    from snowfall.metal.natten_metal import MAX_HEAD_DIM, has_metal_na2d, na2d_metal_fwd
    from snowfall.metal.natten_mps import (
        MPSNeighborhoodAttention2D,
        apply_axial_rope_2d,
        build_axial_rope_cos_sin_2d,
        na2d_mps_ref,
    )

    if backend not in ("auto", "metal", "ref"):
        raise ValueError(f"backend must be 'auto', 'metal', or 'ref', got {backend!r}")

    dev = (
        torch.device(device)
        if device is not None
        else torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    )
    report: dict[str, dict[str, float]] = {}

    for name, case in bundle["cases"].items():
        dtype_name = str(case["dtype"])
        dtype = getattr(torch, dtype_name)
        max_tol, rel_tol = PARITY_LIMITS[dtype_name]
        y_ref = case["y_cuda"].float()

        with torch.no_grad():
            if case["kind"] == "module":
                head_dim = int(case["dim"]) // int(case["num_heads"])
                use_metal = backend == "metal" or (
                    backend == "auto"
                    and dev.type == "mps"
                    and head_dim <= MAX_HEAD_DIM
                    and has_metal_na2d()
                )
                mod = MPSNeighborhoodAttention2D(
                    dim=int(case["dim"]),
                    num_heads=int(case["num_heads"]),
                    kernel_size=case["kernel_size"],
                    dilation=case["dilation"],
                    qkv_bias="qkv.bias" in case["state_dict"],
                    rel_pos_bias="rpb" in case["state_dict"],
                    circular_width=bool(case["circular_width"]),
                    backend="metal" if use_metal else "ref",
                )
                mod.load_state_dict(case["state_dict"], strict=True)
                mod = mod.to(device=dev, dtype=dtype).eval()
                y_hat = mod(case["x"].to(device=dev, dtype=dtype)).cpu().float()
            elif case["kind"] == "na2d_rope":
                q = case["q"].to(device=dev, dtype=dtype)
                k = case["k"].to(device=dev, dtype=dtype)
                v = case["v"].to(device=dev, dtype=dtype)
                h, w, d = q.shape[1], q.shape[2], q.shape[4]
                use_metal = backend == "metal" or (
                    backend == "auto"
                    and dev.type == "mps"
                    and d <= MAX_HEAD_DIM
                    and has_metal_na2d()
                )
                cos, sin = build_axial_rope_cos_sin_2d(
                    h, w, d, theta=float(case["rope_theta"]), device=dev, dtype=dtype
                )
                fn = na2d_metal_fwd if use_metal else na2d_mps_ref
                y_hat = fn(
                    apply_axial_rope_2d(q, cos, sin),
                    apply_axial_rope_2d(k, cos, sin),
                    v,
                    kernel_size=case["kernel_size"],
                    dilation=case["dilation"],
                ).cpu().float()
            elif case["kind"] == "na2d":
                q = case["q"].to(device=dev, dtype=dtype)
                k = case["k"].to(device=dev, dtype=dtype)
                v = case["v"].to(device=dev, dtype=dtype)
                use_metal = backend == "metal" or (
                    backend == "auto"
                    and dev.type == "mps"
                    and q.shape[-1] <= MAX_HEAD_DIM
                    and has_metal_na2d()
                )
                fn = na2d_metal_fwd if use_metal else na2d_mps_ref
                y_hat = fn(
                    q,
                    k,
                    v,
                    kernel_size=case["kernel_size"],
                    dilation=case["dilation"],
                ).cpu().float()
            else:
                raise ValueError(f"Unknown golden case kind {case['kind']!r}")

        effective_backend = "metal" if use_metal else "ref"
        diff = (y_hat - y_ref).abs()
        max_abs = float(diff.max().item())
        rel_l2 = float(torch.linalg.vector_norm(y_hat - y_ref).item() / max(torch.linalg.vector_norm(y_ref).item(), 1e-12))
        passed = (max_abs <= max_tol) and (rel_l2 <= rel_tol)
        report[name] = {
            "max_abs_err": max_abs,
            "rel_l2_err": rel_l2,
            "passed": float(passed),
        }
        status = "PASS" if passed else "FAIL"
        print(
            f"[{status}] {name} ({dev}, {effective_backend}): "
            f"max_abs={max_abs:.2e} (<= {max_tol:.1e}), rel_l2={rel_l2:.2e} (<= {rel_tol:.1e})"
        )

    if any(r["passed"] == 0.0 for r in report.values()):
        raise AssertionError("One or more NATTEN golden parity checks failed")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Colab CUDA NATTEN golden generator & MPS parity checker.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--generate", type=Path, help="Generate CUDA golden bundle at path (run on Colab).")
    group.add_argument("--verify", type=Path, help="Verify local MPS Stage A against golden bundle.")
    parser.add_argument("--device", default=None, help="Override verification device (mps|cpu).")
    parser.add_argument(
        "--backend",
        default="auto",
        choices=("auto", "metal", "ref"),
        help="NATTEN2D backend for verification (auto|metal|ref).",
    )
    args = parser.parse_args(argv)

    if args.generate is not None:
        generate_golden_cuda(args.generate)
        return 0
    bundle = torch.load(args.verify, map_location="cpu", weights_only=False)
    verify_golden_bundle(bundle, device=args.device, backend=args.backend)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
