"""
pattern.py
==========
Bolt pattern geometry.

Coordinates are in the *joint plane* (x, y) with z normal to the joint plane,
forming a right-handed system. Units: mm.

A :class:`BoltPattern` only stores geometry. Load-sharing weights (fastener
areas) are supplied by the fastener definition at analysis time.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np


@dataclass
class BoltPattern:
    """
    Geometry of a group of fasteners.

    Parameters
    ----------
    x, y : array-like
        Fastener coordinates in the joint plane (mm).
    name : str
        Descriptive name.
    """

    x: np.ndarray
    y: np.ndarray
    name: str = "Bolt pattern"
    _labels: Optional[Sequence[str]] = field(default=None, repr=False)

    def __post_init__(self):
        self.x = np.atleast_1d(np.asarray(self.x, dtype=float)).ravel()
        self.y = np.atleast_1d(np.asarray(self.y, dtype=float)).ravel()
        if self.x.shape != self.y.shape:
            raise ValueError(f"x and y must have the same length ({self.x.size} != {self.y.size}).")
        if self.x.size == 0:
            raise ValueError("A bolt pattern needs at least one fastener.")
        if not (np.all(np.isfinite(self.x)) and np.all(np.isfinite(self.y))):
            raise ValueError("Fastener coordinates must be finite.")
        pts = np.column_stack([self.x, self.y])
        if len(np.unique(np.round(pts, 9), axis=0)) != len(pts):
            raise ValueError("Two or more fasteners share the same location.")

    # ------------------------------------------------------------------ basics
    @property
    def n(self) -> int:
        """Number of fasteners."""
        return self.x.size

    @property
    def labels(self) -> list[str]:
        if self._labels is not None:
            return list(self._labels)
        return [str(i + 1) for i in range(self.n)]

    def centroid(self, weights: Optional[np.ndarray] = None) -> tuple[float, float]:
        """Weighted centroid (weights default to equal)."""
        w = np.ones(self.n) if weights is None else np.broadcast_to(np.asarray(weights, float), (self.n,))
        return float(np.sum(w * self.x) / np.sum(w)), float(np.sum(w * self.y) / np.sum(w))

    def translated(self, dx: float, dy: float) -> "BoltPattern":
        return BoltPattern(self.x + dx, self.y + dy, name=self.name, _labels=self._labels)

    # ------------------------------------------------------------ generators
    @classmethod
    def circular(cls, diameter: float, num_bolts: int, offset_angle_deg: float = 0.0,
                 center: tuple[float, float] = (0.0, 0.0), name: str = "Circular pattern") -> "BoltPattern":
        """Bolts equally spaced on a pitch circle of ``diameter``."""
        if num_bolts < 1:
            raise ValueError("num_bolts must be >= 1.")
        if diameter <= 0:
            raise ValueError("diameter must be positive.")
        ang = np.linspace(0.0, 2.0 * np.pi, num_bolts, endpoint=False) + np.radians(offset_angle_deg)
        x = center[0] + 0.5 * diameter * np.cos(ang)
        y = center[1] + 0.5 * diameter * np.sin(ang)
        # Remove floating point noise such as cos(90 deg) = 6e-17
        x[np.abs(x - center[0]) < 1e-12 * diameter] = center[0]
        y[np.abs(y - center[1]) < 1e-12 * diameter] = center[1]
        return cls(x, y, name=name)

    @classmethod
    def rectangular(cls, num_x: int, num_y: int, pitch_x: float, pitch_y: float,
                    origin: tuple[float, float] = (0.0, 0.0), centered: bool = False,
                    name: str = "Rectangular pattern") -> "BoltPattern":
        """
        ``num_x`` x ``num_y`` grid. Bolts are numbered row by row starting at
        the lowest y. If ``centered`` the grid centroid is placed at ``origin``.
        """
        if num_x < 1 or num_y < 1:
            raise ValueError("num_x and num_y must be >= 1.")
        if (num_x > 1 and pitch_x <= 0) or (num_y > 1 and pitch_y <= 0):
            raise ValueError("Pitches must be positive.")
        xs = np.arange(num_x) * pitch_x
        ys = np.arange(num_y) * pitch_y
        if centered:
            xs = xs - xs.mean()
            ys = ys - ys.mean()
        X, Y = np.meshgrid(xs + origin[0], ys + origin[1])
        return cls(X.ravel(), Y.ravel(), name=name)

    @classmethod
    def custom(cls, coordinates: Sequence[Sequence[float]], name: str = "Custom pattern") -> "BoltPattern":
        """From an (N, 2) array-like of (x, y) coordinates."""
        c = np.asarray(coordinates, dtype=float)
        if c.ndim != 2 or c.shape[1] != 2:
            raise ValueError("coordinates must have shape (N, 2).")
        return cls(c[:, 0], c[:, 1], name=name)
