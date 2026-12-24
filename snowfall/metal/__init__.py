"""Apple Silicon MPS / Metal porting layer (Stage A reference + Stage B fused Metal) for NATTEN2D and 2D axial RoPE."""

from snowfall.metal.natten_metal import (
    has_metal_na2d,
    install_metal_natten_backend,
    na2d_dispatch,
    na2d_metal_fwd,
)
from snowfall.metal.natten_mps import (
    MPSNeighborhoodAttention2D,
    apply_axial_rope_2d,
    build_axial_rope_cos_sin_2d,
    na2d_mps_ref,
)

__all__ = [
    "MPSNeighborhoodAttention2D",
    "apply_axial_rope_2d",
    "build_axial_rope_cos_sin_2d",
    "has_metal_na2d",
    "install_metal_natten_backend",
    "na2d_dispatch",
    "na2d_metal_fwd",
    "na2d_mps_ref",
]
