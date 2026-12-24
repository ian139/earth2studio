"""Stage A pure-PyTorch MPS reference for NATTEN2D (shifted windows, dilation, circular E/W) and 2D axial RoPE."""

from __future__ import annotations

from functools import lru_cache
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


def _as_pair(value: int | Sequence[int], name: str) -> tuple[int, int]:
    if isinstance(value, int):
        return value, value
    vals = tuple(int(v) for v in value)
    if len(vals) != 2:
        raise ValueError(f"{name} must be an int or 2-tuple, got {value!r}")
    return vals[0], vals[1]


@lru_cache(maxsize=256)
def _shifted_window_indices_cpu(
    length: int,
    kernel_size: int,
    dilation: int = 1,
    circular: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build exact 1D NATTEN shifted-window key indices and relative position indices.

    Returns
    -------
    key_idx : torch.Tensor of shape (length, kernel_size), dtype=int64
        Exact in-bounds key index for every query position `i` and kernel offset `k`.
    rel_idx : torch.Tensor of shape (length, kernel_size), dtype=int64
        Relative position bias index in `[0, 2 * kernel_size - 2]` where
        `rel = (kernel_size - 1) + (j - i) // dilation` (matching NATTEN's RPB table).
    """
    if kernel_size < 1 or kernel_size % 2 == 0:
        raise ValueError(f"NATTEN kernel_size must be a positive odd integer, got {kernel_size}")
    if dilation < 1:
        raise ValueError(f"dilation must be >= 1, got {dilation}")

    radius = (kernel_size - 1) // 2
    offsets = torch.arange(kernel_size, dtype=torch.long)

    if circular:
        if length < 1:
            raise ValueError(f"length must be >= 1, got {length}")
        q_pos = torch.arange(length, dtype=torch.long)[:, None]
        rel_steps = (offsets - radius)[None, :]  # [-r, ..., +r]
        key_idx = (q_pos + rel_steps * dilation) % length
        rel_idx = (rel_steps + (kernel_size - 1)).expand(length, kernel_size).clone()
        return key_idx, rel_idx

    if length < kernel_size * dilation:
        raise ValueError(
            f"Axis length {length} must be >= kernel_size * dilation ({kernel_size * dilation}) "
            "for non-circular NATTEN2D"
        )

    q_pos = torch.arange(length, dtype=torch.long)
    if dilation == 1:
        # Standard Hassani et al. shifted boundary window:
        # start = 0 if i < r; L - K if i > L - 1 - r; else i - r
        start = torch.clamp(q_pos - radius, min=0, max=length - kernel_size)
        key_idx = start[:, None] + offsets[None, :]
        rel_idx = (key_idx - q_pos[:, None]) + (kernel_size - 1)
        return key_idx, rel_idx

    # Dilated NATTEN: apply exact shifted window on each interleaved sub-grid (i % d)
    mod = q_pos % dilation
    sub_len = (length - 1 - mod) // dilation + 1
    sub_q = q_pos // dilation
    sub_start = torch.clamp(sub_q - radius, min=0)
    sub_start = torch.minimum(sub_start, sub_len - kernel_size)
    sub_key = sub_start[:, None] + offsets[None, :]
    key_idx = mod[:, None] + sub_key * dilation
    rel_idx = (sub_key - sub_q[:, None]) + (kernel_size - 1)
    return key_idx, rel_idx


def _window_indices(
    length: int,
    kernel_size: int,
    dilation: int,
    circular: bool,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    key_cpu, rel_cpu = _shifted_window_indices_cpu(length, kernel_size, dilation, circular)
    if device.type == "cpu":
        return key_cpu, rel_cpu
    return key_cpu.to(device=device), rel_cpu.to(device=device)


def na2d_mps_ref(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    kernel_size: int | Sequence[int],
    *,
    dilation: int | Sequence[int] = 1,
    scale: float | None = None,
    rpb: torch.Tensor | None = None,
    circular_width: bool = False,
    chunk_h: int | None = 8,
) -> torch.Tensor:
    """Exact Stage A reference 2D neighborhood attention for CPU/MPS/CUDA.

    Parameters
    ----------
    query, key, value : torch.Tensor
        Tensors of shape ``(B, H, W, Nh, D)`` (matching NATTEN v0.17+ ``na2d``).
    kernel_size : int | tuple[int, int]
        Odd neighborhood kernel height and width ``(kh, kw)``.
    dilation : int | tuple[int, int], optional
        Neighborhood dilation ``(dh, dw)``, default ``1``.
    scale : float | None, optional
        Attention logit scale; defaults to ``D ** -0.5``.
    rpb : torch.Tensor | None, optional
        Optional relative position bias table of shape ``(Nh, 2*kh - 1, 2*kw - 1)``.
    circular_width : bool, optional
        When True, wraps width indices modulo ``W`` (fuses Atlas E/W circular padding).
    chunk_h : int | None, optional
        Tile height rows in chunks of ``chunk_h`` to keep peak intermediate memory
        low on large spatial grids without altering numerical results.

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

    b, h, w, nh, d = query.shape
    kh, kw = _as_pair(kernel_size, "kernel_size")
    dh, dw = _as_pair(dilation, "dilation")
    attn_scale = float(d**-0.5) if scale is None else float(scale)
    out_dtype = query.dtype
    device = query.device

    idx_h, rel_h = _window_indices(h, kh, dh, False, device)
    idx_w, rel_w = _window_indices(w, kw, dw, circular_width, device)

    # Permute to (B, Nh, H, W, D) for contiguous spatial gathers
    q_bh = query.permute(0, 3, 1, 2, 4).contiguous()
    k_bh = key.permute(0, 3, 1, 2, 4).contiguous()
    v_bh = value.permute(0, 3, 1, 2, 4).contiguous()

    # Flatten spatial (H, W) into single linear index per (h_chunk, W, kh, kw)
    k_flat = k_bh.reshape(b, nh, h * w, d)
    v_flat = v_bh.reshape(b, nh, h * w, d)

    step = h if (chunk_h is None or chunk_h <= 0 or chunk_h >= h) else int(chunk_h)
    out_chunks: list[torch.Tensor] = []

    for h0 in range(0, h, step):
        h1 = min(h0 + step, h)
        hc = h1 - h0

        # 2D gathered indices: (hc, W, kh, kw) -> flattened to (hc * W * kh * kw,)
        ih = idx_h[h0:h1, None, :, None]  # (hc, 1, kh, 1)
        iw = idx_w[None, :, None, :]      # (1, W, 1, kw)
        lin = (ih * w + iw).reshape(-1)   # (hc * W * kh * kw,)

        k_win = k_flat.index_select(2, lin).reshape(b, nh, hc, w, kh * kw, d)
        v_win = v_flat.index_select(2, lin).reshape(b, nh, hc, w, kh * kw, d)
        q_blk = q_bh[:, :, h0:h1, :, :]  # (B, Nh, hc, W, D)

        # Accumulate logits & softmax strictly in fp32 for bf16/fp16 stability
        logits = torch.einsum("bnhwd,bnhwkd->bnhwk", q_blk.float(), k_win.float()) * attn_scale
        if rpb is not None:
            rh = rel_h[h0:h1, None, :, None].expand(hc, w, kh, kw)
            rw = rel_w[None, :, None, :].expand(hc, w, kh, kw)
            bias = rpb[:, rh, rw].reshape(1, nh, hc, w, kh * kw).float()
            logits = logits + bias

        attn = F.softmax(logits, dim=-1)
        out_blk = torch.einsum("bnhwk,bnhwkd->bnhwd", attn, v_win.float()).to(out_dtype)
        out_chunks.append(out_blk)

    out_bh = torch.cat(out_chunks, dim=2)
    return out_bh.permute(0, 2, 3, 1, 4).contiguous()


class MPSNeighborhoodAttention2D(nn.Module):
    """Drop-in MPS/CPU replacement for `natten.NeighborhoodAttention2D`.

    Preserves exact submodule names (`qkv`, `proj`, optional `rpb`) so NVIDIA Atlas
    checkpoints load verbatim with `load_state_dict(..., strict=True)`.
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        kernel_size: int | Sequence[int],
        dilation: int | Sequence[int] = 1,
        qkv_bias: bool = True,
        qk_scale: float | None = None,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        rel_pos_bias: bool = False,
        circular_width: bool = False,
        chunk_h: int | None = 8,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim ({dim}) must be divisible by num_heads ({num_heads})")
        if backend not in ("auto", "metal", "ref"):
            raise ValueError(f"backend must be 'auto', 'metal', or 'ref', got {backend!r}")
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = qk_scale or self.head_dim**-0.5
        self.kernel_size = _as_pair(kernel_size, "kernel_size")
        self.dilation = _as_pair(dilation, "dilation")
        self.circular_width = circular_width
        self.chunk_h = chunk_h
        self.backend = backend

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        if rel_pos_bias:
            kh, kw = self.kernel_size
            self.rpb = nn.Parameter(torch.zeros(num_heads, 2 * kh - 1, 2 * kw - 1))
        else:
            self.register_parameter("rpb", None)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass on `(B, H, W, C)` input."""
        b, h, w, c = x.shape
        qkv = self.qkv(x).reshape(b, h, w, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=3)

        use_metal = False
        if self.backend == "metal":
            use_metal = True
        elif self.backend == "auto" and x.device.type == "mps":
            from snowfall.metal.natten_metal import MAX_HEAD_DIM, has_metal_na2d

            use_metal = (
                self.head_dim <= MAX_HEAD_DIM
                and q.dtype in (torch.float32, torch.float16, torch.bfloat16)
                and has_metal_na2d()
            )

        if use_metal:
            from snowfall.metal.natten_metal import na2d_metal_fwd

            out = na2d_metal_fwd(
                q,
                k,
                v,
                kernel_size=self.kernel_size,
                dilation=self.dilation,
                scale=self.scale,
                rpb=self.rpb,
                circular_width=self.circular_width,
            )
        else:
            out = na2d_mps_ref(
                q,
                k,
                v,
                kernel_size=self.kernel_size,
                dilation=self.dilation,
                scale=self.scale,
                rpb=self.rpb,
                circular_width=self.circular_width,
                chunk_h=self.chunk_h,
            )
        out = out.reshape(b, h, w, c)
        return self.proj_drop(self.proj(out))


def build_axial_rope_cos_sin_2d(
    height: int,
    width: int,
    head_dim: int,
    theta: float = 10000.0,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure-PyTorch 2D axial RoPE `(cos, sin)` tables matching PhysicsNeMo `natten2d_rope`.

    Returns `(cos, sin)` each of shape `(height, width, head_dim)`:
    - First `head_dim // 2` channels encode height positions `0..height-1`
    - Second `head_dim // 2` channels encode width positions `0..width-1`
    Each half repeats its `(dim/4)` frequency angles `[ang, ang]` for standard
    `rotate_half` application: `x * cos + rotate_half(x) * sin`.
    """
    if head_dim % 4 != 0:
        raise ValueError(f"2D axial RoPE requires head_dim % 4 == 0, got {head_dim}")

    dev = torch.device(device) if device is not None else torch.device("cpu")
    axis_dim = head_dim // 2
    inv_freq = 1.0 / (
        float(theta)
        ** (torch.arange(0, axis_dim, 2, device=dev, dtype=torch.float32) / float(axis_dim))
    )

    pos_h = torch.arange(height, device=dev, dtype=torch.float32)
    pos_w = torch.arange(width, device=dev, dtype=torch.float32)

    angles_h = torch.outer(pos_h, inv_freq)  # (H, head_dim // 4)
    angles_w = torch.outer(pos_w, inv_freq)  # (W, head_dim // 4)

    # Duplicate each half for rotate_half pairing within each axial subspace
    emb_h = torch.cat([angles_h, angles_h], dim=-1)[:, None, :].expand(height, width, axis_dim)
    emb_w = torch.cat([angles_w, angles_w], dim=-1)[None, :, :].expand(height, width, axis_dim)
    emb = torch.cat([emb_h, emb_w], dim=-1)  # (H, W, head_dim)

    return emb.cos().to(dtype=dtype), emb.sin().to(dtype=dtype)


def _rotate_half_axial(x: torch.Tensor) -> torch.Tensor:
    """Apply `rotate_half` independently within the height-half and width-half subspaces."""
    x_h, x_w = x.chunk(2, dim=-1)
    h1, h2 = x_h.chunk(2, dim=-1)
    w1, w2 = x_w.chunk(2, dim=-1)
    return torch.cat([-h2, h1, -w2, w1], dim=-1)


def apply_axial_rope_2d(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    """Apply 2D axial RoPE tables `(H, W, D)` to `(B, H, W, Nh, D)` queries or keys."""
    if x.ndim != 5:
        raise ValueError(f"Expected 5D tensor (B, H, W, Nh, D), got {tuple(x.shape)}")
    cos_b = cos.to(device=x.device, dtype=x.dtype)[None, :, :, None, :]
    sin_b = sin.to(device=x.device, dtype=x.dtype)[None, :, :, None, :]
    return x * cos_b + _rotate_half_axial(x) * sin_b
