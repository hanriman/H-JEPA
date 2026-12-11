"""Deterministic test-time OOD visual shift transforms for planning evaluation.

Applied in [0, 1] float32 RGB space before ImageNet normalization, mirroring the
controlled background-shift evaluation protocol in "BatchNorm Breaks LeJEPA"
(https://happyfox.dev/blog/batchnorm-breaks-lejepa/): live observations receive
the shift while goal frames remain unmodified in-domain observations by default.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import torch


def _soft_background_mask(
    img: torch.Tensor,
    *,
    luma_low: float = 0.55,
    luma_high: float = 0.80,
    chroma_low: float = 0.05,
    chroma_high: float = 0.20,
) -> torch.Tensor:
    """Soft mask selecting bright, low-saturation background/floor pixels.

    Expects channel-first RGB tensor (..., 3, H, W) in [0, 1].
    In FourRoom, the white floor [1, 1, 1] gets weight 1.0 while black walls
    [0, 0, 0] and saturated red/colored agent & distractor dots get weight 0.0.
    """
    max_c = img.max(dim=-3, keepdim=True).values
    min_c = img.min(dim=-3, keepdim=True).values
    chroma = max_c - min_c
    luma_w = ((min_c - luma_low) / max(luma_high - luma_low, 1e-6)).clamp(0.0, 1.0)
    chroma_w = ((chroma_high - chroma) / max(chroma_high - chroma_low, 1e-6)).clamp(0.0, 1.0)
    return luma_w * chroma_w


class OODVisualShift:
    """Callable transform applying a controlled OOD appearance shift in [0, 1] RGB.

    Supported shift types:
      - ``none``: identity
      - ``dark_bg``: darkens bright neutral background pixels toward ``target_rgb``
        (default ``(0.55, 0.55, 0.55)``) with blend strength ``alpha`` in [0, 1]
      - ``tint_bg``: shifts bright neutral background pixels toward ``target_rgb``
        (default ``(0.60, 0.68, 0.78)``) with blend strength ``alpha`` in [0, 1]
      - ``brightness``: scales global luminance by ``factor`` (default ``0.70``)
      - ``contrast``: scales contrast around 0.5 by ``factor`` (default ``0.70``)
      - ``gaussian_noise``: adds zero-mean Gaussian pixel noise with ``std`` (default ``0.05``)
    """

    SUPPORTED_TYPES = frozenset(
        {"none", "dark_bg", "tint_bg", "brightness", "contrast", "gaussian_noise"}
    )

    def __init__(
        self,
        shift_type: str = "none",
        *,
        alpha: float = 1.0,
        target_rgb: Sequence[float] | None = None,
        factor: float | None = None,
        std: float = 0.05,
        seed: int | None = 0,
        luma_low: float = 0.55,
        luma_high: float = 0.80,
        chroma_low: float = 0.05,
        chroma_high: float = 0.20,
    ) -> None:
        self.shift_type = str(shift_type or "none").lower()
        if self.shift_type not in self.SUPPORTED_TYPES:
            raise ValueError(
                f"Unsupported OOD visual shift type '{shift_type}'. "
                f"Supported: {sorted(self.SUPPORTED_TYPES)}"
            )
        self.alpha = float(alpha)
        if target_rgb is None:
            if self.shift_type == "dark_bg":
                target_rgb = (0.55, 0.55, 0.55)
            elif self.shift_type == "tint_bg":
                target_rgb = (0.60, 0.68, 0.78)
            else:
                target_rgb = (0.55, 0.55, 0.55)
        if len(target_rgb) != 3:
            raise ValueError(f"target_rgb must have 3 values, got {target_rgb}")
        self.target_rgb = tuple(float(c) for c in target_rgb)
        self.factor = 0.70 if factor is None else float(factor)
        self.std = float(std)
        self.seed = seed
        self.luma_low = float(luma_low)
        self.luma_high = float(luma_high)
        self.chroma_low = float(chroma_low)
        self.chroma_high = float(chroma_high)
        self._call_idx = 0

    def __call__(self, img: torch.Tensor) -> torch.Tensor:
        if self.shift_type == "none":
            return img
        if not torch.is_tensor(img) or img.ndim < 3 or img.size(-3) != 3:
            raise ValueError(
                f"OODVisualShift expects channel-first RGB tensor (..., 3, H, W), "
                f"got {type(img)} with shape {getattr(img, 'shape', None)}"
            )

        out = img.float()
        if self.shift_type in {"dark_bg", "tint_bg"}:
            mask = _soft_background_mask(
                out,
                luma_low=self.luma_low,
                luma_high=self.luma_high,
                chroma_low=self.chroma_low,
                chroma_high=self.chroma_high,
            )
            view_shape = [1] * out.ndim
            view_shape[-3] = 3
            target = out.new_tensor(self.target_rgb).view(*view_shape)
            blend = (self.alpha * mask).clamp(0.0, 1.0)
            out = out * (1.0 - blend) + target * blend
        elif self.shift_type == "brightness":
            out = (out * self.factor).clamp(0.0, 1.0)
        elif self.shift_type == "contrast":
            out = ((out - 0.5) * self.factor + 0.5).clamp(0.0, 1.0)
        elif self.shift_type == "gaussian_noise":
            if self.seed is not None:
                gen = torch.Generator(device=out.device)
                gen.manual_seed(int(self.seed) + self._call_idx)
                self._call_idx += 1
                noise = torch.randn(out.shape, generator=gen, device=out.device, dtype=out.dtype)
            else:
                noise = torch.randn_like(out)
            out = (out + self.std * noise).clamp(0.0, 1.0)

        return out.to(dtype=img.dtype)


def build_ood_visual_shift(ood_cfg: Mapping | None) -> OODVisualShift | None:
    """Build an OODVisualShift transform from an eval config dict, or None if disabled."""
    if not ood_cfg:
        return None
    shift_type = str(ood_cfg.get("type", "none") or "none").lower()
    if shift_type == "none":
        return None
    kwargs = {
        k: v
        for k, v in ood_cfg.items()
        if k not in {"type", "apply_to"} and v is not None
    }
    return OODVisualShift(shift_type=shift_type, **kwargs)
