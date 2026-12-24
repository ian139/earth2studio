"""Stage B fused Flash-style Metal kernel for NATTEN2D on Apple Silicon MPS.

Eliminates intermediate ``(K_win, V_win)`` materialization via a 32-lane SIMD-group-per-query
online-softmax kernel supporting ``float32``, ``float16``, and ``bfloat16`` inputs,
shifted boundary windows (``dilation == 1`` and ``dilation > 1``), optional relative
position bias (``rpb``), and fused ``circular_width`` wraparound.
"""

from __future__ import annotations

import sys
import types
from functools import lru_cache
from typing import Any, Sequence

import torch

MAX_HEAD_DIM = 256
_SIMD_WIDTH = 32
_DEFAULT_GROUP_SIZE = 128

_SUPPORTED_DTYPES = {
    torch.float32: "na2d_fwd_f32",
    torch.float16: "na2d_fwd_f16",
    torch.bfloat16: "na2d_fwd_bf16",
}

_MSL_SOURCE = r"""
#include <metal_stdlib>
using namespace metal;

template <typename T, int N_CHUNKS>
inline void na2d_fwd_unrolled(
    device const T *Q,
    device const T *K,
    device const T *V,
    device const float *RPB,
    device T *Out,
    const int H,
    const int W,
    const int Nh,
    const int D,
    const int kh,
    const int kw,
    const int dh,
    const int dw,
    const int circular_w,
    const int has_rpb,
    const int rpb_w,
    const float scale,
    const int b,
    const int nh,
    const int ih,
    const int iw,
    const uint lane
) {
    const int q_base = (((b * H + ih) * W + iw) * Nh + nh) * D;
    constexpr float LOG2E = 1.4426950408889634f;
    const float scale_log2e = scale * LOG2E;

    float q_reg[N_CHUNKS];
    float acc_reg[N_CHUNKS];
    #pragma unroll
    for (int c = 0; c < N_CHUNKS; ++c) {
        const int d_idx = (int)lane + (c << 5);
        q_reg[c] = (d_idx < D) ? float(Q[q_base + d_idx]) * scale_log2e : 0.0f;
        acc_reg[c] = 0.0f;
    }

    const int rad_h = (kh - 1) >> 1;
    const int rad_w = (kw - 1) >> 1;

    int h_start, h_mod, h_sub_q;
    if (dh == 1) {
        h_mod = 0;
        h_sub_q = ih;
        h_start = clamp(ih - rad_h, 0, H - kh);
    } else {
        h_mod = ih % dh;
        const int h_sub_len = (H - 1 - h_mod) / dh + 1;
        h_sub_q = ih / dh;
        h_start = clamp(h_sub_q - rad_h, 0, h_sub_len - kh);
    }

    int w_start = 0;
    int w_mod = 0;
    int w_sub_q = 0;
    if (circular_w == 0) {
        if (dw == 1) {
            w_mod = 0;
            w_sub_q = iw;
            w_start = clamp(iw - rad_w, 0, W - kw);
        } else {
            w_mod = iw % dw;
            const int w_sub_len = (W - 1 - w_mod) / dw + 1;
            w_sub_q = iw / dw;
            w_start = clamp(w_sub_q - rad_w, 0, w_sub_len - kw);
        }
    }

    const bool fast_circ = (circular_w != 0) && (rad_w * dw < W);
    const int rpb_h = 2 * kh - 1;
    const int rpb_nh_off = nh * rpb_h * rpb_w;

    float m_val = -INFINITY;
    float l_val = 0.0f;

    for (int oh = 0; oh < kh; ++oh) {
        const int h_sub_k = h_start + oh;
        const int jh = (dh == 1) ? h_sub_k : (h_mod + h_sub_k * dh);
        const int rh = (h_sub_k - h_sub_q) + (kh - 1);
        const int row_base = (b * H + jh) * W;
        const int rpb_row_off = rpb_nh_off + rh * rpb_w;

        for (int ow = 0; ow < kw; ++ow) {
            int jw, rw;
            if (circular_w != 0) {
                const int rel_step = ow - rad_w;
                const int raw = iw + rel_step * dw;
                if (fast_circ) {
                    jw = (raw < 0) ? (raw + W) : ((raw >= W) ? (raw - W) : raw);
                } else {
                    jw = ((raw % W) + W) % W;
                }
                rw = rel_step + (kw - 1);
            } else {
                const int w_sub_k = w_start + ow;
                jw = (dw == 1) ? w_sub_k : (w_mod + w_sub_k * dw);
                rw = (w_sub_k - w_sub_q) + (kw - 1);
            }

            const int kv_base = ((row_base + jw) * Nh + nh) * D;

            float partial = 0.0f;
            #pragma unroll
            for (int c = 0; c < N_CHUNKS; ++c) {
                const int d_idx = (int)lane + (c << 5);
                if (d_idx < D) {
                    partial = fma(q_reg[c], float(K[kv_base + d_idx]), partial);
                }
            }
            float score = simd_sum(partial);
            if (has_rpb != 0) {
                score = fma(RPB[rpb_row_off + rw], LOG2E, score);
            }

            const float m_new = max(m_val, score);
            const float alpha = (m_val > -INFINITY) ? exp2(m_val - m_new) : 0.0f;
            const float p = exp2(score - m_new);
            l_val = fma(l_val, alpha, p);

            #pragma unroll
            for (int c = 0; c < N_CHUNKS; ++c) {
                const int d_idx = (int)lane + (c << 5);
                if (d_idx < D) {
                    acc_reg[c] = fma(p, float(V[kv_base + d_idx]), acc_reg[c] * alpha);
                }
            }
            m_val = m_new;
        }
    }

    const float inv_l = 1.0f / l_val;
    #pragma unroll
    for (int c = 0; c < N_CHUNKS; ++c) {
        const int d_idx = (int)lane + (c << 5);
        if (d_idx < D) {
            Out[q_base + d_idx] = T(acc_reg[c] * inv_l);
        }
    }
}

template <typename T>
inline void na2d_fwd_dispatch(
    device const T *Q,
    device const T *K,
    device const T *V,
    device const float *RPB,
    device T *Out,
    device const int32_t *params,
    constant float &scale,
    uint tid,
    uint lane
) {
    const int B = params[0];
    const int H = params[1];
    const int W = params[2];
    const int Nh = params[3];
    const int D = params[4];
    const int kh = params[5];
    const int kw = params[6];
    const int dh = params[7];
    const int dw = params[8];
    const int circular_w = params[9];
    const int has_rpb = params[10];
    const int rpb_w = params[11];

    const int q_idx = (int)(tid >> 5);
    const int total_q = B * Nh * H * W;
    if (q_idx >= total_q) return;

    int tmp = q_idx;
    const int iw = tmp % W; tmp /= W;
    const int ih = tmp % H; tmp /= H;
    const int nh = tmp % Nh;
    const int b = tmp / Nh;

    const int n_chunks = (D + 31) >> 5;
    switch (n_chunks) {
        case 1: na2d_fwd_unrolled<T, 1>(Q, K, V, RPB, Out, H, W, Nh, D, kh, kw, dh, dw, circular_w, has_rpb, rpb_w, scale, b, nh, ih, iw, lane); break;
        case 2: na2d_fwd_unrolled<T, 2>(Q, K, V, RPB, Out, H, W, Nh, D, kh, kw, dh, dw, circular_w, has_rpb, rpb_w, scale, b, nh, ih, iw, lane); break;
        case 3: na2d_fwd_unrolled<T, 3>(Q, K, V, RPB, Out, H, W, Nh, D, kh, kw, dh, dw, circular_w, has_rpb, rpb_w, scale, b, nh, ih, iw, lane); break;
        case 4: na2d_fwd_unrolled<T, 4>(Q, K, V, RPB, Out, H, W, Nh, D, kh, kw, dh, dw, circular_w, has_rpb, rpb_w, scale, b, nh, ih, iw, lane); break;
        case 5: na2d_fwd_unrolled<T, 5>(Q, K, V, RPB, Out, H, W, Nh, D, kh, kw, dh, dw, circular_w, has_rpb, rpb_w, scale, b, nh, ih, iw, lane); break;
        case 6: na2d_fwd_unrolled<T, 6>(Q, K, V, RPB, Out, H, W, Nh, D, kh, kw, dh, dw, circular_w, has_rpb, rpb_w, scale, b, nh, ih, iw, lane); break;
        case 7: na2d_fwd_unrolled<T, 7>(Q, K, V, RPB, Out, H, W, Nh, D, kh, kw, dh, dw, circular_w, has_rpb, rpb_w, scale, b, nh, ih, iw, lane); break;
        case 8: na2d_fwd_unrolled<T, 8>(Q, K, V, RPB, Out, H, W, Nh, D, kh, kw, dh, dw, circular_w, has_rpb, rpb_w, scale, b, nh, ih, iw, lane); break;
    }
}

kernel void na2d_fwd_f32(
    device const float *Q [[buffer(0)]],
    device const float *K [[buffer(1)]],
    device const float *V [[buffer(2)]],
    device const float *RPB [[buffer(3)]],
    device float *Out [[buffer(4)]],
    device const int32_t *params [[buffer(5)]],
    constant float &scale [[buffer(6)]],
    uint tid [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    na2d_fwd_dispatch<float>(Q, K, V, RPB, Out, params, scale, tid, lane);
}

kernel void na2d_fwd_f16(
    device const half *Q [[buffer(0)]],
    device const half *K [[buffer(1)]],
    device const half *V [[buffer(2)]],
    device const float *RPB [[buffer(3)]],
    device half *Out [[buffer(4)]],
    device const int32_t *params [[buffer(5)]],
    constant float &scale [[buffer(6)]],
    uint tid [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    na2d_fwd_dispatch<half>(Q, K, V, RPB, Out, params, scale, tid, lane);
}

kernel void na2d_fwd_bf16(
    device const bfloat *Q [[buffer(0)]],
    device const bfloat *K [[buffer(1)]],
    device const bfloat *V [[buffer(2)]],
    device const float *RPB [[buffer(3)]],
    device bfloat *Out [[buffer(4)]],
    device const int32_t *params [[buffer(5)]],
    constant float &scale [[buffer(6)]],
    uint tid [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    na2d_fwd_dispatch<bfloat>(Q, K, V, RPB, Out, params, scale, tid, lane);
}
"""


def _as_pair(value: int | Sequence[int], name: str) -> tuple[int, int]:
    if isinstance(value, int):
        return value, value
    vals = tuple(int(v) for v in value)
    if len(vals) != 2:
        raise ValueError(f"{name} must be an int or 2-tuple, got {value!r}")
    return vals[0], vals[1]


@lru_cache(maxsize=1)
def _get_shader_library() -> Any:
    if not torch.backends.mps.is_available() or not hasattr(torch.mps, "compile_shader"):
        raise RuntimeError("Metal NATTEN2D requires PyTorch MPS with torch.mps.compile_shader")
    return torch.mps.compile_shader(_MSL_SOURCE)


@lru_cache(maxsize=1)
def has_metal_na2d() -> bool:
    """Return True if the fused Stage B Metal NATTEN2D shader is available on this host."""
    if not torch.backends.mps.is_available() or not hasattr(torch.mps, "compile_shader"):
        return False
    try:
        _get_shader_library()
        return True
    except Exception:
        return False


@lru_cache(maxsize=1)
def _dummy_rpb_mps() -> torch.Tensor:
    return torch.zeros(1, device="mps", dtype=torch.float32)


@lru_cache(maxsize=256)
def _params_tensor_mps(
    b: int,
    h: int,
    w: int,
    nh: int,
    d: int,
    kh: int,
    kw: int,
    dh: int,
    dw: int,
    circular_width: int,
    has_rpb: int,
    rpb_w: int,
) -> torch.Tensor:
    return torch.tensor(
        [b, h, w, nh, d, kh, kw, dh, dw, circular_width, has_rpb, rpb_w],
        device="mps",
        dtype=torch.int32,
    )


def na2d_metal_fwd(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    kernel_size: int | Sequence[int],
    *,
    dilation: int | Sequence[int] = 1,
    scale: float | None = None,
    rpb: torch.Tensor | None = None,
    circular_width: bool = False,
) -> torch.Tensor:
    """Fused Stage B Metal NATTEN2D forward pass on Apple Silicon MPS.

    Parameters
    ----------
    query, key, value : torch.Tensor
        MPS tensors of shape ``(B, H, W, Nh, D)`` with ``D <= 256`` and dtype in
        ``{float32, float16, bfloat16}``.
    kernel_size : int | tuple[int, int]
        Odd neighborhood kernel height and width ``(kh, kw)``.
    dilation : int | tuple[int, int], optional
        Neighborhood dilation ``(dh, dw)``, default ``1``.
    scale : float | None, optional
        Attention logit scale; defaults to ``D ** -0.5``.
    rpb : torch.Tensor | None, optional
        Optional relative position bias table of shape ``(Nh, 2*kh - 1, 2*kw - 1)``.
    circular_width : bool, optional
        When True, wraps width indices modulo ``W`` in integer arithmetic.

    Returns
    -------
    torch.Tensor
        Attention output of shape ``(B, H, W, Nh, D)`` with dtype matching ``query``.
    """
    if query.ndim != 5:
        raise ValueError(f"Expected 5D tensor (B, H, W, Nh, D), got shape {tuple(query.shape)}")
    if key.shape != query.shape or value.shape != query.shape:
        raise ValueError(
            f"Q, K, V shapes must match; got {tuple(query.shape)}, {tuple(key.shape)}, {tuple(value.shape)}"
        )
    if query.device.type != "mps" or key.device.type != "mps" or value.device.type != "mps":
        raise ValueError(
            f"na2d_metal_fwd requires MPS tensors, got {query.device}, {key.device}, {value.device}"
        )
    if query.dtype not in _SUPPORTED_DTYPES:
        raise ValueError(
            f"na2d_metal_fwd supports float32/float16/bfloat16, got {query.dtype}"
        )
    if key.dtype != query.dtype or value.dtype != query.dtype:
        raise ValueError(
            f"Q, K, V dtypes must match; got {query.dtype}, {key.dtype}, {value.dtype}"
        )

    b, h, w, nh, d = query.shape
    if d < 1 or d > MAX_HEAD_DIM:
        raise ValueError(f"na2d_metal_fwd requires 1 <= D <= {MAX_HEAD_DIM}, got D={d}")

    kh, kw = _as_pair(kernel_size, "kernel_size")
    dh, dw = _as_pair(dilation, "dilation")
    if kh < 1 or kh % 2 == 0 or kw < 1 or kw % 2 == 0:
        raise ValueError(f"NATTEN kernel_size must be positive odd integers, got {(kh, kw)}")
    if dh < 1 or dw < 1:
        raise ValueError(f"dilation must be >= 1, got {(dh, dw)}")
    if h < kh * dh:
        raise ValueError(
            f"Height {h} must be >= kh * dh ({kh * dh}) for non-circular height axis"
        )
    if circular_width:
        if w < 1:
            raise ValueError(f"Width must be >= 1 for circular_width, got {w}")
    elif w < kw * dw:
        raise ValueError(
            f"Width {w} must be >= kw * dw ({kw * dw}) for non-circular NATTEN2D"
        )

    if b == 0 or h == 0 or w == 0 or nh == 0:
        return torch.empty_like(query)

    has_rpb = 0
    rpb_w = 2 * kw - 1
    if rpb is not None:
        expected_rpb = (nh, 2 * kh - 1, rpb_w)
        if tuple(rpb.shape) != expected_rpb:
            raise ValueError(f"Expected rpb shape {expected_rpb}, got {tuple(rpb.shape)}")
        rpb_buf = rpb.to(device=query.device, dtype=torch.float32).contiguous()
        has_rpb = 1
    else:
        rpb_buf = _dummy_rpb_mps()

    q_c = query.contiguous()
    k_c = key.contiguous()
    v_c = value.contiguous()
    out = torch.empty_like(q_c)

    attn_scale = float(d**-0.5) if scale is None else float(scale)
    params = _params_tensor_mps(
        b, h, w, nh, d, kh, kw, dh, dw, int(circular_width), has_rpb, rpb_w
    )

    lib = _get_shader_library()
    kernel_fn = getattr(lib, _SUPPORTED_DTYPES[q_c.dtype])

    total_threads = b * h * w * nh * _SIMD_WIDTH
    group_size = min(_DEFAULT_GROUP_SIZE, total_threads)
    kernel_fn(
        q_c,
        k_c,
        v_c,
        rpb_buf,
        out,
        params,
        attn_scale,
        threads=total_threads,
        group_size=group_size,
    )
    return out


def na2d_dispatch(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    kernel_size: int | Sequence[int],
    dilation: int | Sequence[int] = 1,
    scale: float | None = None,
    rpb: torch.Tensor | None = None,
    **kwargs: Any,
) -> torch.Tensor:
    """Drop-in replacement for `natten.functional.na2d` routing MPS to Stage B Metal."""
    from snowfall.metal.natten_mps import na2d_mps_ref

    circular_width = bool(kwargs.get("circular_width", False))
    if (
        query.device.type == "mps"
        and has_metal_na2d()
        and query.shape[-1] <= MAX_HEAD_DIM
        and query.dtype in (torch.float32, torch.float16, torch.bfloat16)
    ):
        return na2d_metal_fwd(
            query,
            key,
            value,
            kernel_size=kernel_size,
            dilation=dilation,
            scale=scale,
            rpb=rpb,
            circular_width=circular_width,
        )
    return na2d_mps_ref(
        query,
        key,
        value,
        kernel_size=kernel_size,
        dilation=dilation,
        scale=scale,
        rpb=rpb,
        circular_width=circular_width,
    )


def install_metal_natten_backend() -> bool:
    """Register Stage B Metal NATTEN2D into `sys.modules['natten']` when CUDA natten is absent.

    Returns True if the Metal shim was installed, False if native `natten` is already present.
    """
    try:
        import natten  # noqa: F401  # type: ignore[import-not-found]

        return False
    except ImportError:
        pass

    from snowfall.metal.natten_mps import MPSNeighborhoodAttention2D

    mod = types.ModuleType("natten")
    func_mod = types.ModuleType("natten.functional")
    func_mod.na2d = na2d_dispatch  # type: ignore[attr-defined]
    mod.na2d = na2d_dispatch  # type: ignore[attr-defined]
    mod.functional = func_mod  # type: ignore[attr-defined]
    mod.NeighborhoodAttention2D = MPSNeighborhoodAttention2D  # type: ignore[attr-defined]
    mod.HAS_LIBNATTEN = True  # type: ignore[attr-defined]
    mod.__version__ = "0.21.7+metal"  # type: ignore[attr-defined]
    sys.modules["natten"] = mod
    sys.modules["natten.functional"] = func_mod

    # Also patch PhysicsNeMo's functional natten wrapper if installed.
    try:
        import physicsnemo.nn.functional.natten as pn_natten  # type: ignore[import-not-found]
        import physicsnemo.nn.module.dit_layers as pn_dit  # type: ignore[import-not-found]

        pn_natten.na2d = na2d_dispatch
        pn_dit._na2d_func = na2d_dispatch
    except ImportError:
        pass
    return True
