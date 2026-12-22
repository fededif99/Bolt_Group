"""
loads.py
========
External load acting on a bolted joint.

Sign convention (right-handed, joint coordinates)
-------------------------------------------------
* The joint connects a **plate** (the loaded part / fitting) to a **base**
  (the supporting structure). +z points from the base *into* the plate, i.e.
  away from the faying surface.
* ``JointLoad`` is the resultant force/moment **applied to the plate** by the
  rest of the structure, expressed at the reference point ``ref``.
* ``Fz > 0`` pulls the plate away from the base -> fastener tension.
* Moments follow the right-hand rule. Example: a force ``Fy`` applied at a
  height ``h`` above the faying surface (``ref = (0, 0, h)``) produces
  ``Mx = -Fy * h`` about the origin, lifting the fasteners on the -y side.

Units: N, mm, N*mm.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class JointLoad:
    """Force and moment applied to the plate at reference point ``ref`` (x, y, z)."""

    Fx: float = 0.0
    Fy: float = 0.0
    Fz: float = 0.0
    Mx: float = 0.0
    My: float = 0.0
    Mz: float = 0.0
    ref: tuple[float, float, float] = (0.0, 0.0, 0.0)
    name: str = "Load"

    @property
    def force(self) -> np.ndarray:
        return np.array([self.Fx, self.Fy, self.Fz], dtype=float)

    @property
    def moment(self) -> np.ndarray:
        return np.array([self.Mx, self.My, self.Mz], dtype=float)

    def moment_about(self, point: Sequence[float]) -> np.ndarray:
        """Moment vector of this load about ``point`` (x, y, z)."""
        p = np.zeros(3)
        p[: len(point)] = point
        r = np.asarray(self.ref, float) - p
        return self.moment + np.cross(r, self.force)

    def at_point(self, point: Sequence[float]) -> "JointLoad":
        """Statically equivalent load with its reference moved to ``point``."""
        p = np.zeros(3)
        p[: len(point)] = point
        M = self.moment_about(p)
        return JointLoad(self.Fx, self.Fy, self.Fz, *M, ref=tuple(p), name=self.name)

    def scaled(self, factor: float) -> "JointLoad":
        return JointLoad(*(self.force * factor), *(self.moment * factor), ref=self.ref, name=self.name)

    def __add__(self, other: "JointLoad") -> "JointLoad":
        o = other.at_point(self.ref)
        return JointLoad(*(self.force + o.force), *(self.moment + o.moment), ref=self.ref,
                         name=f"{self.name} + {other.name}")

    @classmethod
    def force_at(cls, Fx: float = 0.0, Fy: float = 0.0, Fz: float = 0.0,
                 point: Sequence[float] = (0.0, 0.0, 0.0), name: str = "Load") -> "JointLoad":
        """A pure force applied at ``point`` (e.g. a bracket load at stand-off height h)."""
        p = tuple(float(v) for v in (list(point) + [0.0, 0.0, 0.0])[:3])
        return cls(Fx, Fy, Fz, 0.0, 0.0, 0.0, ref=p, name=name)
