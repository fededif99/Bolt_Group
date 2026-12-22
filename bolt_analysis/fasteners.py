"""
fasteners.py
============
Fastener and joined-plate definitions with ultimate / yield allowables.

All strengths in MPa, dimensions in mm, loads in N.

.. warning::
   The material values in :data:`FASTENER_MATERIALS` and the estimates in
   :meth:`Plate.from_strengths` are typical published figures intended for
   preliminary sizing. For certification-level work, take fastener allowables
   from the fastener specification / MMPDS Ch. 8 and bearing allowables from
   MMPDS for the exact alloy, temper, product form, thickness and basis.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Optional

import numpy as np

KSI = 6.894757  # MPa per ksi

#: Typical fastener material ultimate strengths (MPa). Fsu is the ultimate
#: shear strength of the shank.
FASTENER_MATERIALS: dict[str, dict] = {
    "alloy_steel_125ksi": {"F_tu": 125 * KSI, "F_su": 75 * KSI, "note": "Heat-treated alloy steel, 125 ksi (e.g. AN bolts)"},
    "alloy_steel_160ksi": {"F_tu": 160 * KSI, "F_su": 95 * KSI, "note": "Heat-treated alloy steel, 160 ksi (e.g. NAS high-strength bolts)"},
    "alloy_steel_180ksi": {"F_tu": 180 * KSI, "F_su": 108 * KSI, "note": "Heat-treated alloy steel, 180 ksi"},
    "a286_160ksi":        {"F_tu": 160 * KSI, "F_su": 95 * KSI, "note": "A-286 CRES, 160 ksi"},
    "ti_6al_4v":          {"F_tu": 160 * KSI, "F_su": 95 * KSI, "note": "Ti-6Al-4V fastener, 160 ksi tension / 95 ksi shear"},
    "inconel_718":        {"F_tu": 220 * KSI, "F_su": 125 * KSI, "note": "Inconel 718 fastener, 220 ksi"},
    "iso_8.8":            {"F_tu": 800.0, "F_su": 0.6 * 800.0, "note": "ISO 898-1 class 8.8 (d <= 16 mm); Fsu ~ 0.6 Ftu (approx.)"},
    "iso_10.9":           {"F_tu": 1040.0, "F_su": 0.6 * 1040.0, "note": "ISO 898-1 class 10.9; Fsu ~ 0.6 Ftu (approx.)"},
    "iso_12.9":           {"F_tu": 1220.0, "F_su": 0.6 * 1220.0, "note": "ISO 898-1 class 12.9; Fsu ~ 0.6 Ftu (approx.)"},
}


@dataclass
class Fastener:
    """
    A fastener and its ultimate allowables.

    Provide strengths (``F_su``, ``F_tu``) and thread data, or explicit
    allowables (``P_su``, ``P_tu``), which take precedence.

    Parameters
    ----------
    d : float
        Nominal (shank) diameter, also used for bearing.
    F_su, F_tu : float, optional
        Ultimate shear / tensile strength of the fastener material.
    pitch : float, optional
        ISO metric thread pitch, used to derive the minor-diameter area and
        tensile stress area (ISO 898-1: d - 0.938194 p).
    minor_diameter, tensile_area : float, optional
        Explicit thread data (e.g. UNJ threads), overriding ``pitch``.
    n_shear_planes : int
        Number of shear planes the fastener crosses.
    threads_in_shear_plane : bool
        If True the minor-diameter area is used for shear.
    P_su : float, optional
        Ultimate shear allowable **per shear plane** (single-shear value).
    P_tu : float, optional
        Ultimate tensile allowable.
    """

    d: float
    F_su: Optional[float] = None
    F_tu: Optional[float] = None
    pitch: Optional[float] = None
    minor_diameter: Optional[float] = None
    tensile_area: Optional[float] = None
    n_shear_planes: int = 1
    threads_in_shear_plane: bool = False
    P_su: Optional[float] = None
    P_tu: Optional[float] = None
    name: str = "Fastener"

    def __post_init__(self):
        if self.d <= 0:
            raise ValueError("Fastener diameter must be positive.")
        if self.n_shear_planes < 1:
            raise ValueError("n_shear_planes must be >= 1.")
        for k in ("F_su", "F_tu", "pitch", "minor_diameter", "tensile_area", "P_su", "P_tu"):
            v = getattr(self, k)
            if v is not None and v <= 0:
                raise ValueError(f"{k} must be positive if given.")

    @classmethod
    def from_material(cls, d: float, material: str, **kwargs) -> "Fastener":
        """Create from a :data:`FASTENER_MATERIALS` key."""
        key = material.lower()
        if key not in FASTENER_MATERIALS:
            raise ValueError(f"Unknown fastener material '{material}'. Options: {sorted(FASTENER_MATERIALS)}")
        m = FASTENER_MATERIALS[key]
        kwargs.setdefault("name", f"{d:g} mm {key}")
        return cls(d=d, F_su=m["F_su"], F_tu=m["F_tu"], **kwargs)

    # -------------------------------------------------------------- areas
    @property
    def nominal_area(self) -> float:
        return np.pi / 4 * self.d**2

    @property
    def minor_area(self) -> Optional[float]:
        if self.minor_diameter is not None:
            return np.pi / 4 * self.minor_diameter**2
        if self.pitch is not None:
            return np.pi / 4 * (self.d - 1.226869 * self.pitch) ** 2   # ISO 724 d3
        return None

    @property
    def stress_area(self) -> Optional[float]:
        if self.tensile_area is not None:
            return self.tensile_area
        if self.pitch is not None:
            return np.pi / 4 * (self.d - 0.938194 * self.pitch) ** 2   # ISO 898-1
        return None

    @property
    def shear_area(self) -> float:
        """Area per shear plane."""
        if self.threads_in_shear_plane:
            a = self.minor_area
            if a is None:
                raise ValueError(f"{self.name}: threads in shear plane requires pitch or minor_diameter.")
            return a
        return self.nominal_area

    # --------------------------------------------------------- allowables
    @property
    def shear_allowable(self) -> float:
        """Ultimate shear allowable of the fastener (all shear planes), N."""
        if self.P_su is not None:
            return self.P_su * self.n_shear_planes
        if self.F_su is None:
            raise ValueError(f"{self.name}: provide F_su or P_su.")
        return self.F_su * self.shear_area * self.n_shear_planes

    @property
    def tension_allowable(self) -> float:
        """Ultimate tension allowable, N."""
        if self.P_tu is not None:
            return self.P_tu
        if self.F_tu is None or self.stress_area is None:
            raise ValueError(f"{self.name}: provide P_tu, or F_tu with pitch/tensile_area.")
        return self.F_tu * self.stress_area

    @property
    def stiffness_weight(self) -> float:
        """Relative stiffness used for load sharing (shank area)."""
        return self.nominal_area


@dataclass
class Plate:
    """
    A joined part (sheet, flange, fitting lug) checked for bearing and shear-out.

    Bearing allowables follow the MMPDS convention: values at edge-distance
    ratios e/D = 1.5 and 2.0, interpolated linearly in between.

    Parameters
    ----------
    t : float
        Thickness at the fastener.
    F_bru_15, F_bru_20 : float
        Ultimate bearing strength at e/D = 1.5 and 2.0.
    F_bry_15, F_bry_20 : float, optional
        Yield bearing strength at e/D = 1.5 and 2.0 (limit-load check).
    F_su : float, optional
        Ultimate shear strength (shear-out / tear-out check).
    edge_distance : float, optional
        Minimum distance from fastener centre to the edge in the load direction.
        If omitted, e/D = 1.5 values are used and the shear-out check is skipped.
    load_fraction : float
        Fraction of the fastener shear load reacted by this plate in bearing
        (1.0 for single shear and the centre plate of a double-shear joint;
        0.5 for each outer plate of a symmetric double-shear joint).
    """

    t: float
    F_bru_15: float
    F_bru_20: float
    F_bry_15: Optional[float] = None
    F_bry_20: Optional[float] = None
    F_su: Optional[float] = None
    edge_distance: Optional[float] = None
    load_fraction: float = 1.0
    name: str = "Plate"

    def __post_init__(self):
        if self.t <= 0:
            raise ValueError("Plate thickness must be positive.")
        if not (0 < self.load_fraction <= 1.0):
            raise ValueError("load_fraction must be in (0, 1].")
        if self.F_bru_20 < self.F_bru_15:
            warnings.warn(f"{self.name}: F_bru at e/D=2.0 is lower than at e/D=1.5.", stacklevel=2)
        if self.edge_distance is not None and self.edge_distance <= 0:
            raise ValueError("edge_distance must be positive if given.")

    @classmethod
    def from_strengths(cls, t: float, F_tu: float, F_ty: Optional[float] = None, name: str = "Plate",
                       **kwargs) -> "Plate":
        """
        Rough estimate of bearing allowables from Ftu/Fty, for preliminary work
        only: F_bru ~ 1.5/1.9 Ftu and F_bry ~ 1.4/1.65 Fty at e/D = 1.5/2.0,
        F_su ~ 0.6 Ftu. These ratios are lower-end values for common aluminium,
        steel and titanium alloys (MMPDS). Replace with MMPDS values for final analysis.
        """
        warnings.warn(f"{name}: bearing allowables estimated from Ftu/Fty; use MMPDS values for final analysis.",
                      stacklevel=2)
        kwargs.setdefault("F_su", 0.6 * F_tu)
        return cls(t=t, F_bru_15=1.5 * F_tu, F_bru_20=1.9 * F_tu,
                   F_bry_15=None if F_ty is None else 1.4 * F_ty,
                   F_bry_20=None if F_ty is None else 1.65 * F_ty,
                   name=name, **kwargs)

    @classmethod
    def from_beam_fea_material(cls, material, t: float, **kwargs) -> "Plate":
        """Estimate from a ``beam_fea.Material`` (uses ultimate_strength / yield_strength)."""
        if getattr(material, "ultimate_strength", None) is None:
            raise ValueError("beam_fea material has no ultimate_strength.")
        kwargs.setdefault("name", getattr(material, "name", "Plate"))
        return cls.from_strengths(t, material.ultimate_strength, getattr(material, "yield_strength", None), **kwargs)

    # ----------------------------------------------------------------- helpers
    @staticmethod
    def _interp(e_over_D: Optional[float], v15: float, v20: float) -> tuple[float, Optional[str]]:
        if e_over_D is None:
            return v15, None
        if e_over_D >= 2.0:
            return v20, None
        if e_over_D >= 1.5:
            return v15 + (v20 - v15) * (e_over_D - 1.5) / 0.5, None
        return v15 * e_over_D / 1.5, (f"e/D = {e_over_D:.2f} < 1.5 is outside MMPDS bearing data; "
                                     "allowable reduced in proportion to e/D (verify by test or other data).")

    def bearing_ultimate(self, d: float) -> tuple[float, Optional[str]]:
        """Ultimate bearing allowable stress for fastener diameter ``d``."""
        eD = None if self.edge_distance is None else self.edge_distance / d
        return self._interp(eD, self.F_bru_15, self.F_bru_20)

    def bearing_yield(self, d: float) -> tuple[Optional[float], Optional[str]]:
        if self.F_bry_15 is None or self.F_bry_20 is None:
            return None, None
        eD = None if self.edge_distance is None else self.edge_distance / d
        return self._interp(eD, self.F_bry_15, self.F_bry_20)

    def shear_out_allowable(self, d: float) -> Optional[float]:
        """Ultimate shear-out load, two shear planes: 2 t (e - d/2) F_su."""
        if self.F_su is None or self.edge_distance is None:
            return None
        return 2.0 * self.t * max(self.edge_distance - 0.5 * d, 0.0) * self.F_su
