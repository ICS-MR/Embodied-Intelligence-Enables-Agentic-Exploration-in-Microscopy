"""Generic frame-rendering contracts for microscope controllers."""

from typing import Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class FrameRenderer(Protocol):
    """Transform a raw camera frame into the image exposed to callers."""

    auto_contrast_enabled: bool

    def render(
        self,
        image: np.ndarray,
        *,
        objective_label: str,
        channel_label: str,
        exposure_ms: float,
    ) -> np.ndarray:
        """Return the rendered frame for the supplied microscope state."""


class IdentityFrameRenderer:
    """Leave real-microscope camera frames unchanged."""

    auto_contrast_enabled = True

    def render(
        self,
        image: np.ndarray,
        *,
        objective_label: str,
        channel_label: str,
        exposure_ms: float,
    ) -> np.ndarray:
        del objective_label, channel_label, exposure_ms
        return np.asarray(image).copy()
