"""
distribution.py
===============
Distribution of an external joint load to the individual fasteners.

Assumptions (classical rigid-plate / elastic-fastener method, Bruhn Ch. D1,
Niu "Airframe Stress Analysis and Sizing" Ch. 9):

* The plate is rigid; fasteners are linear springs whose stiffness is
  proportional to their area (``weights``). For a uniform group the weights
  cancel out.
* **In-plane (shear)**: direct share ``F * w_i / sum(w)`` plus torsion about
  the weighted centroid, ``q_i = Mz * w_i * r_i / Ip`` with
  ``Ip = sum(w * r^2)``, acting perpendicular to ``r_i``.
* **Out-of-plane (tension)**, two methods:

  ``'elastic'``
      Linear distribution about the weighted centroid, full unsymmetric
      bending (any pattern, ``Ixy != 0`` allowed). Compressive values mean the
      compression is carried by the faying surface; they are reported but
      fasteners are only checked for the tensile part. Appropriate for
      joints with no clear pivot edge (e.g. flexible base, preloaded joint,
      net tension).

  ``'heel'``
      Plate pivots about a user-defined heel line (compression edge).
      Fastener loads are proportional to their distance from that line;
      only fasteners on the lifting side carry load. The compression
      resultant ``C`` acts on the heel line and the solution is statically
      exact: sum Fz and the moment about the heel line are both satisfied, and
      the location of ``C`` along the line is solved from the remaining
      moment equation. Usually the more conservative choice for flanges, end
      plates and tension fittings. If the load opens the whole joint (``C < 0``)
      the elastic method is used instead (no contact -> linear distribution is
      exact).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .loads import JointLoad
from .pattern import BoltPattern

_REL_TOL = 1e-9


@dataclass
class BoltLoads:
    """Per-fastener loads (limit level, i.e. as applied)."""

    Qx: np.ndarray              # in-plane shear components (N)
    Qy: np.ndarray
    P_signed: np.ndarray        # out-of-plane, +tension / -compression (N)
    method: str
    centroid: tuple[float, float]
    info: dict = field(default_factory=dict)
    messages: list[str] = field(default_factory=list)

    @property
    def Q(self) -> np.ndarray:
        """Resultant shear per fastener (N)."""
        return np.hypot(self.Qx, self.Qy)

    @property
    def P(self) -> np.ndarray:
        """Fastener tension (compression set to zero) (N)."""
        return np.clip(self.P_signed, 0.0, None)


def _warn(msgs: list[str], text: str):
    msgs.append(text)
    warnings.warn(text, stacklevel=3)


def _scale(load: JointLoad, pattern: BoltPattern) -> tuple[float, float]:
    """Characteristic force and length used for tolerances."""
    span = max(np.ptp(pattern.x), np.ptp(pattern.y), 1.0)
    f = max(np.linalg.norm(load.force), np.linalg.norm(load.moment) / span, 1e-12)
    return f, span


# --------------------------------------------------------------------------- shear
def distribute_shear(pattern: BoltPattern, weights: np.ndarray, load: JointLoad) -> tuple[np.ndarray, np.ndarray, tuple[float, float]]:
    """In-plane fastener loads (direct + torsion about the weighted centroid)."""
    w = np.broadcast_to(np.asarray(weights, float), (pattern.n,)).copy()
    xc, yc = pattern.centroid(w)
    dx, dy = pattern.x - xc, pattern.y - yc
    Mz = load.moment_about((xc, yc, 0.0))[2]
    W = w.sum()
    Ip = np.sum(w * (dx**2 + dy**2))
    f, span = _scale(load, pattern)

    Qx = w * load.Fx / W
    Qy = w * load.Fy / W
    if Ip > _REL_TOL * W * span**2:
        omega = Mz / Ip
        Qx = Qx - w * omega * dy
        Qy = Qy + w * omega * dx
    elif abs(Mz) > 1e-9 * f * span:
        raise ValueError("The pattern has no polar moment of inertia (single fastener) "
                         f"but an in-plane torque Mz = {Mz:.4g} N*mm acts about its centroid.")
    return Qx, Qy, (xc, yc)


# ------------------------------------------------------------------ tension: elastic
def _tension_elastic(pattern: BoltPattern, w: np.ndarray, load: JointLoad) -> tuple[np.ndarray, dict]:
    xc, yc = pattern.centroid(w)
    dx, dy = pattern.x - xc, pattern.y - yc
    M = load.moment_about((xc, yc, 0.0))
    Mx, My = M[0], M[1]
    W = w.sum()
    Ixx, Iyy, Ixy = np.sum(w * dy**2), np.sum(w * dx**2), np.sum(w * dx * dy)

    # P_i = w_i (a + b dx_i + c dy_i);  equilibrium:
    #   sum P = Fz,  sum P dy = Mx,  -sum P dx = My
    a = load.Fz / W
    K = np.array([[Iyy, Ixy], [Ixy, Ixx]])
    rhs = np.array([-My, Mx])
    sol, *_ = np.linalg.lstsq(K, rhs, rcond=None)
    b, c = sol
    P = w * (a + b * dx + c * dy)

    # Verify the moment can actually be carried (collinear patterns)
    f, span = _scale(load, pattern)
    achieved = np.array([np.sum(P * dx), np.sum(P * dy)])
    if np.linalg.norm(achieved - rhs) > 1e-6 * f * span:
        raise ValueError("Collinear fastener pattern cannot react the applied out-of-plane moment "
                         f"(Mx={Mx:.4g}, My={My:.4g} N*mm about the centroid).")
    return P, {"Ixx": Ixx, "Iyy": Iyy, "Ixy": Ixy, "Mx_c": Mx, "My_c": My}


# --------------------------------------------------------------------- tension: heel
def _tension_heel(pattern: BoltPattern, w: np.ndarray, load: JointLoad,
                  heel_point: tuple[float, float], heel_angle_deg: float,
                  msgs: list[str]) -> tuple[np.ndarray, dict, str]:
    th = np.radians(heel_angle_deg)
    t = np.array([np.cos(th), np.sin(th), 0.0])     # along heel line
    nrm = np.array([-np.sin(th), np.cos(th), 0.0])  # towards lifting side
    x0, y0 = heel_point
    rx, ry = pattern.x - x0, pattern.y - y0
    d = rx * nrm[0] + ry * nrm[1]                    # distance from heel line
    a = rx * t[0] + ry * t[1]                        # position along heel line

    f, span = _scale(load, pattern)
    M0 = load.moment_about((x0, y0, 0.0))
    M_line = float(M0 @ t)     # tends to lift the +n side when positive
    M_n = float(M0 @ nrm)

    lifting = d > 1e-9 * span
    if M_line < -1e-9 * f * span:
        raise ValueError(
            "The applied moment lifts the heel side of the specified heel line "
            f"(M about heel line = {M_line:.4g} N*mm). Put the heel on the opposite edge "
            "(or reverse heel_angle_deg) or use method='elastic'.")
    if not np.any(lifting) and M_line > 1e-9 * f * span:
        raise ValueError("No fasteners lie on the lifting side (+n) of the heel line.")

    P = np.zeros(pattern.n)
    if M_line > 0:
        k = M_line / np.sum(w[lifting] * d[lifting] ** 2)
        P[lifting] = k * w[lifting] * d[lifting]
    C = P.sum() - load.Fz                             # compression resultant on heel

    if C < -1e-9 * f:
        _warn(msgs, "Heel method: the load opens the whole joint (no contact, C < 0). "
                    "Switched to the elastic method, which is exact without contact.")
        P, info = _tension_elastic(pattern, w, load)
        return P, info, "elastic (heel fallback)"

    info = {"heel_point": (x0, y0), "heel_angle_deg": heel_angle_deg,
            "M_heel": M_line, "C_heel": max(C, 0.0), "d": d}
    if C > 1e-9 * f:
        a_C = (M_n + np.sum(P * a)) / C
        info["a_C"] = a_C
        info["C_point"] = (x0 + a_C * t[0], y0 + a_C * t[1])
        tol = 1e-6 * span
        if a_C < a.min() - tol or a_C > a.max() + tol:
            _warn(msgs, f"Heel method: the compression resultant falls {a_C:.1f} mm along the heel line, "
                        "outside the fastener extent. The remaining in-plane moment component is not "
                        "well represented; check the plate size or use method='elastic'.")
    elif abs(M_n) > 1e-6 * f * span:
        _warn(msgs, "Heel method: no contact force available to balance the moment about the axis "
                    "normal to the heel line; use method='elastic'.")
    return P, info, "heel"


def distribute_loads(pattern: BoltPattern, weights: np.ndarray, load: JointLoad,
                     method: str = "elastic", heel_point: Optional[tuple[float, float]] = None,
                     heel_angle_deg: float = 0.0) -> BoltLoads:
    """
    Distribute ``load`` to the fasteners of ``pattern``.

    Parameters
    ----------
    weights : array-like
        Relative fastener stiffness (normally the shank area).
    method : {'elastic', 'heel'}
        Out-of-plane distribution method (see module docstring).
    heel_point, heel_angle_deg :
        Heel (pivot) line for ``method='heel'``: a point on the line and the
        line direction in degrees from +x. The lifting side is to the *left*
        of the direction vector (normal = (-sin, cos)).
    """
    w = np.broadcast_to(np.asarray(weights, float), (pattern.n,)).copy()
    if np.any(w <= 0):
        raise ValueError("Fastener weights (areas) must be positive.")
    msgs: list[str] = []
    Qx, Qy, cen = distribute_shear(pattern, w, load)

    method = method.lower()
    if method == "elastic":
        P, info = _tension_elastic(pattern, w, load)
        used = "elastic"
        if np.any(P < 0) and np.any(P > 0) and abs(load.Fz) + np.linalg.norm(load.moment) > 0:
            info["note"] = ("Some fasteners show compression; the elastic method assumes the faying "
                            "surface carries it about the fastener centroid. For flanges with a "
                            "definite pivot edge, method='heel' is more conservative.")
    elif method == "heel":
        if heel_point is None:
            raise ValueError("method='heel' requires heel_point (and heel_angle_deg).")
        P, info, used = _tension_heel(pattern, w, load, heel_point, heel_angle_deg, msgs)
    else:
        raise ValueError("method must be 'elastic' or 'heel'.")

    return BoltLoads(Qx=Qx, Qy=Qy, P_signed=P, method=used, centroid=cen, info=info, messages=msgs)
