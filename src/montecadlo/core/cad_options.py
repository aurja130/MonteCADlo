"""Display-only CAD tessellation settings; no optional geometry dependency."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class CADViewOptions:
    bounds: tuple[tuple[float, float, float], tuple[float, float, float]] | None = None
    deflection: float | None = None  # desired linear display error in cm
    angle: float = 15.0  # angular deflection in degrees
    by: Literal["material", "cell"] = "material"
    visible_only: bool = True


DEFAULT_CAD_VIEW_OPTIONS = CADViewOptions()
