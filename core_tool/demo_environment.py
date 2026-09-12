"""Demo virtual-environment rendering without an MMCore dependency.

The pure transform helpers simulate the optical and camera effects that the
Micro-Manager DemoCamera does not provide natively in "Fluorescent Beads"
mode. :class:`DemoFrameRenderer` composes those helpers using the configured
objective, exposure, channel and sensor settings.
"""

from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np

from bootstrap.config import normalize_demo_environment
from bootstrap.microscope_semantics import channel_semantic_for_label, objective_pixel_size_um


def apply_demo_objective_transform(
    image: np.ndarray,
    *,
    crop_fraction: float,
) -> np.ndarray:
    """Simulate a narrower field of view at higher objective magnification.

    The caller computes ``crop_fraction`` from calibrated objective pixel sizes.
    The selected central field is resized back to the source dimensions so image
    shape and downstream tool contracts remain unchanged.
    """
    arr = np.asarray(image)
    if arr.ndim != 2 or arr.size == 0:
        return arr.copy()

    try:
        fraction = float(crop_fraction)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Demo objective crop fraction must be numeric, got {crop_fraction!r}.") from exc
    if not np.isfinite(fraction) or fraction <= 0 or fraction > 1.0:
        raise ValueError(f"Demo objective crop fraction must be in (0, 1], got {crop_fraction!r}.")
    if fraction >= 0.999999:
        return arr.copy()

    height, width = arr.shape
    crop_height = max(1, min(height, int(round(height * fraction))))
    crop_width = max(1, min(width, int(round(width * fraction))))
    start_y = (height - crop_height) // 2
    start_x = (width - crop_width) // 2
    cropped = arr[start_y:start_y + crop_height, start_x:start_x + crop_width]
    resized = cv2.resize(cropped, (width, height), interpolation=cv2.INTER_LINEAR)
    if resized.dtype != arr.dtype:
        resized = resized.astype(arr.dtype, copy=False)
    return resized


def apply_demo_exposure_gain(
    image: np.ndarray,
    *,
    exposure_ms: float,
    reference_ms: float,
    max_gain: float,
) -> np.ndarray:
    """Scale a grayscale demo image by exposure/reference, clamped to max_gain.

    Deterministic linear camera model: low exposure dims the image and high
    exposure saturates at the dtype maximum. Integer dtypes are handled safely.
    """
    arr = np.asarray(image)
    if arr.ndim != 2 or arr.size == 0:
        return arr
    if reference_ms <= 0 or max_gain <= 0:
        return arr.copy()
    gain = max(0.0, min(float(max_gain), float(exposure_ms) / float(reference_ms)))
    if abs(gain - 1.0) < 1e-9:
        return arr.copy()
    if np.issubdtype(arr.dtype, np.integer):
        info = np.iinfo(arr.dtype)
        scaled = arr.astype(np.float32) * gain
        return np.clip(np.rint(scaled), info.min, info.max).astype(arr.dtype)
    return (arr * gain).astype(arr.dtype, copy=False)


def apply_demo_channel_response(image: np.ndarray, *, channel_key: str) -> np.ndarray:
    """Apply deterministic EIMS channel response curves to a demo frame."""
    arr = np.asarray(image)
    if arr.ndim != 2 or arr.size == 0:
        return arr.copy()

    response = {
        "dapi": (0.85, 1.35),
        "fitc": (1.10, 0.92),
        "tritc": (1.28, 0.78),
    }.get(str(channel_key or "").strip().lower())
    if response is None:
        return arr.copy()

    if np.issubdtype(arr.dtype, np.integer):
        max_value = float(np.iinfo(arr.dtype).max)
    else:
        max_value = max(float(np.nanmax(arr)), 1.0)
    gamma, gain = response
    normalized = np.clip(arr.astype(np.float32) / max(max_value, 1.0), 0.0, 1.0)
    normalized = np.power(normalized, gamma) * gain
    return np.clip(normalized * max_value, 0.0, max_value).astype(arr.dtype, copy=False)


def build_demo_defect_mask(
    shape: Tuple[int, int],
    *,
    fraction: float,
    drop: bool,
    saturate: bool,
    seed: int,
) -> Optional[Dict[str, np.ndarray]]:
    """Build a static sensor-defect index map for a given image shape.

    Returns None when neither drop nor saturate is enabled. Dead pixels are set
    to the dtype minimum (0) and saturated pixels to the dtype maximum. The mask
    is deterministic for a given seed, and drop/saturate sets are disjoint.
    """
    if not drop and not saturate:
        return None
    height, width = shape
    n_pixels = height * width
    if n_pixels <= 0:
        return None
    fraction = max(0.0, min(1.0, float(fraction)))
    n_each = int(round(n_pixels * fraction))
    rng = np.random.default_rng(seed)
    permutation = rng.permutation(n_pixels)
    mask: Dict[str, np.ndarray] = {}
    if drop:
        mask["drop"] = permutation[:n_each]
    if saturate:
        start = n_each if drop else 0
        mask["saturate"] = permutation[start:start + n_each]
    return mask


def apply_demo_defects(image: np.ndarray, mask: Optional[Dict[str, np.ndarray]]) -> np.ndarray:
    """Apply a pre-built sensor-defect mask to a grayscale demo image."""
    arr = np.array(image, copy=True)
    if arr.ndim != 2 or arr.size == 0 or not mask:
        return arr
    flat = arr.reshape(-1)
    drop_idx = mask.get("drop")
    if drop_idx is not None and len(drop_idx):
        flat[drop_idx] = 0
    sat_idx = mask.get("saturate")
    if sat_idx is not None and len(sat_idx):
        if np.issubdtype(arr.dtype, np.integer):
            flat[sat_idx] = np.iinfo(arr.dtype).max
        else:
            flat[sat_idx] = float(np.finfo(arr.dtype).max)
    return arr


def apply_demo_image_pipeline(
    image: np.ndarray,
    *,
    crop_fraction: float,
    exposure_ms: float,
    reference_ms: float,
    max_gain: float,
    defect_mask: Optional[Dict[str, np.ndarray]],
    channel_key: str,
) -> np.ndarray:
    """Apply the complete EIMS virtual imaging model in display-safe order."""
    transformed = apply_demo_objective_transform(image, crop_fraction=crop_fraction)
    transformed = apply_demo_exposure_gain(
        transformed,
        exposure_ms=exposure_ms,
        reference_ms=reference_ms,
        max_gain=max_gain,
    )
    transformed = apply_demo_defects(transformed, defect_mask)
    return apply_demo_channel_response(transformed, channel_key=channel_key)

class DemoFrameRenderer:
    """Render DemoCamera frames using EIMS virtual optical/camera settings."""

    auto_contrast_enabled = False

    def __init__(self, system_config: Any) -> None:
        self.system_config = system_config
        self.environment = normalize_demo_environment(
            getattr(system_config, "demo_environment", {})
        )
        self._defect_mask: Optional[Dict[str, np.ndarray]] = None
        self._defect_mask_shape: Optional[Tuple[int, int]] = None

    def _reference_pixel_size_um(self) -> float:
        """Return the widest configured Demo field in calibrated micrometres per pixel."""
        pixel_sizes = []
        for objective_key, entry in getattr(self.system_config, "objectives", {}).items():
            if not isinstance(entry, dict):
                continue
            label = str(entry.get("label") or "").strip()
            if not label:
                continue
            try:
                pixel_size_um = objective_pixel_size_um(label, self.system_config)
            except ValueError as exc:
                raise RuntimeError(
                    f"Demo objective '{objective_key}' requires a valid pixel_size_um calibration: {exc}"
                ) from exc
            pixel_sizes.append(float(pixel_size_um))
        if not pixel_sizes:
            raise RuntimeError("Demo image postprocessing requires at least one calibrated objective.")
        return max(pixel_sizes)

    def _objective_crop_fraction(self, objective_label: str) -> float:
        """Derive visible FOV width from the selected objective's pixel calibration."""
        selected_pixel_size_um = objective_pixel_size_um(objective_label, self.system_config)
        reference_pixel_size_um = self._reference_pixel_size_um()
        crop_fraction = float(selected_pixel_size_um) / float(reference_pixel_size_um)
        if not np.isfinite(crop_fraction) or crop_fraction <= 0:
            raise RuntimeError(
                f"Invalid Demo objective crop fraction for '{objective_label}': {crop_fraction!r}."
            )
        if crop_fraction > 1.0 + 1e-9:
            raise RuntimeError(
                "Demo objective pixel calibration implies a wider field than the DemoCamera reference: "
                f"selected={selected_pixel_size_um!r} um/px, reference={reference_pixel_size_um!r} um/px."
            )
        return min(1.0, crop_fraction)

    def _defect_mask_for(self, shape: Tuple[int, int]) -> Optional[Dict[str, np.ndarray]]:
        key = tuple(shape)
        if self._defect_mask is None or self._defect_mask_shape != key:
            environment = self.environment
            self._defect_mask = build_demo_defect_mask(
                key,
                fraction=float(environment["sensor_defect_fraction"]),
                drop=bool(environment["sensor_drop_pixels"]),
                saturate=bool(environment["sensor_saturate_pixels"]),
                seed=int(environment["sensor_defect_seed"]),
            )
            self._defect_mask_shape = key
        return self._defect_mask

    def render(
        self,
        image: np.ndarray,
        *,
        objective_label: str,
        channel_label: str,
        exposure_ms: float,
    ) -> np.ndarray:
        """Apply the complete Demo optical and camera model to a raw frame."""
        image_array = np.asarray(image)
        return apply_demo_image_pipeline(
            image_array,
            crop_fraction=self._objective_crop_fraction(objective_label),
            exposure_ms=exposure_ms,
            reference_ms=float(self.environment["exposure_reference_ms"]),
            max_gain=float(self.environment["exposure_max_gain"]),
            defect_mask=self._defect_mask_for(tuple(image_array.shape)),
            channel_key=channel_semantic_for_label(channel_label, self.system_config),
        )
