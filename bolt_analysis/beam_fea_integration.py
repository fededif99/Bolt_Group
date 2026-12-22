"""
beam_fea_integration.py
=======================
Bridge between ``beam_fea`` (2D beam finite element solver) and
``bolt_analysis`` (3D bolted-joint checks).

Coordinate mapping at a beam node
---------------------------------
``beam_fea`` is a planar 2D beam solver with global axes:
* Beam axis:  ``+X`` (axial force ``N``)
* Transverse: ``+Y`` (shear force ``V``)
* Out-of-plane: ``+Z`` (bending moment ``Mz``, CCW positive)

At a **support node** (fixed or pinned), ``solver.reactions`` contains the
support reaction acting *on the beam* ``[Rx, Ry, Rmz]``. By Newton's 3rd law,
the load applied *by the beam onto the supporting bracket / bolted joint* is:

    F_on_joint = -R_on_beam = [-Rx, -Ry, -Rmz]

Mapping from beam coordinates ``(X, Y, Z)`` to the bolted-joint coordinates
``(x_j, y_j, z_j)`` (where ``+z_j`` pulls the plate away from the base,
``+x_j`` and ``+y_j`` lie in the joint faying plane):

1. ``axis_map='end_plate'`` (default — e.g. cantilever wall / splice flange
   perpendicular to the beam X axis):
   * ``+z_j`` along beam ``+X`` (or ``-X`` if ``outward_sign=-1``)
   * ``+y_j`` along beam ``+Y``
   * ``+x_j`` along beam ``-Z`` (for ``outward_sign=+1``, keeping RHS)
   * So a beam support reaction ``(-Rx, -Ry, -Rmz)`` gives:
     ``Fz = -outward_sign * Rx`` (tension when pulling away from wall),
     ``Fy = -Ry`` (in-plane shear),
     ``Mx = +outward_sign * Rmz`` (Wait — derived explicitly via rotation matrix ``R`` below!).

2. ``axis_map='base_plate'`` (joint faying plane parallel to beam X–Z plane,
   e.g. vertical column bolted to a horizontal floor or lug mounted on a flat):
   * ``+z_j`` along beam ``+Y`` (pull-out upward)
   * ``+x_j`` along beam ``+X`` (in-plane shear along beam)
   * ``+y_j`` along beam ``-Z`` (right-handed: ``z_j × x_j = y_j``)

Using an explicit proper rotation matrix ``R`` (``det(R) = +1``) guarantees
exact right-handed transformation of both forces and moments with zero sign bugs.
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

from .fasteners import Fastener, Plate
from .joint import DesignFactors, JointResult, analyze_joint
from .loads import JointLoad
from .pattern import BoltPattern


def _basis_matrix(axis_map: str, outward_sign: int = 1) -> np.ndarray:
    """
    Return the 3x3 proper rotation matrix ``R`` mapping vectors from
    beam global coordinates ``(X_b, Y_b, Z_b)`` to joint coordinates ``(x_j, y_j, z_j)``:

        v_joint = R @ v_beam

    Every row of ``R`` is the joint basis vector expressed in beam coordinates.
    """
    s = 1.0 if outward_sign >= 0 else -1.0
    if axis_map == "end_plate":
        # Joint normal (+z_j) = s * X_b, joint +y_j = Y_b.
        # To keep right-handed (x_j = y_j × z_j):
        #   x_j = (0,1,0) × (s,0,0) = (0,0,-s)
        ex = np.array([0.0, 0.0, -s])
        ey = np.array([0.0, 1.0, 0.0])
        ez = np.array([s, 0.0, 0.0])
    elif axis_map == "base_plate":
        # Joint normal (+z_j) = s * Y_b, joint +x_j = X_b.
        # To keep right-handed (y_j = z_j × x_j):
        #   y_j = (0,s,0) × (1,0,0) = (0,0,-s)
        ex = np.array([1.0, 0.0, 0.0])
        ey = np.array([0.0, 0.0, -s])
        ez = np.array([0.0, s, 0.0])
    else:
        raise ValueError(f"Unknown axis_map '{axis_map}'. Use 'end_plate' or 'base_plate'.")

    R = np.vstack([ex, ey, ez])
    if not np.isclose(np.linalg.det(R), 1.0):
        raise AssertionError("Transformation matrix must be right-handed (det=+1).")
    return R


def load_from_beam_reaction(
    solver,
    node: int,
    *,
    axis_map: str = "end_plate",
    outward_sign: int = 1,
    ref: tuple[float, float, float] = (0.0, 0.0, 0.0),
    name: Optional[str] = None,
) -> JointLoad:
    """
    Extract the nodal reaction at ``node`` from a solved ``beam_fea.BeamSolver``
    and convert it into a :class:`JointLoad` acting *on* the bolted joint.

    Notes
    -----
    For a left-end fixed support on a cantilever extending in ``+X``, the wall
    is on the ``-X`` side and the beam pulls in ``+X`` (into the plate/wall
    interface). Therefore ``outward_sign=+1`` gives ``Fz > 0`` when the beam
    pulls in ``+X`` (tension on the bolts holding the end plate to the wall).
    For a right-end fixed support where the wall is on the ``+X`` side, pass
    ``outward_sign=-1``.
    """
    if getattr(solver, "reactions", None) is None:
        raise ValueError("beam_fea solver has no reactions yet. Call solver.solve_static() first.")

    rx = float(solver.reactions[3 * node])
    ry = float(solver.reactions[3 * node + 1])
    rmz = float(solver.reactions[3 * node + 2])

    # Load applied BY the beam ON the support joint = -reaction
    F_beam = np.array([-rx, -ry, 0.0], dtype=float)
    M_beam = np.array([0.0, 0.0, -rmz], dtype=float)

    R = _basis_matrix(axis_map, outward_sign=outward_sign)
    F_j = R @ F_beam
    M_j = R @ M_beam

    return JointLoad(
        Fx=float(F_j[0]), Fy=float(F_j[1]), Fz=float(F_j[2]),
        Mx=float(M_j[0]), My=float(M_j[1]), Mz=float(M_j[2]),
        ref=ref,
        name=name or f"beam_fea node {node} reaction",
    )


def load_from_beam_cut(
    solver,
    position: float,
    *,
    axis_map: str = "end_plate",
    outward_sign: int = 1,
    ref: tuple[float, float, float] = (0.0, 0.0, 0.0),
    name: Optional[str] = None,
) -> JointLoad:
    """
    Extract internal forces ``(N, V, M)`` at path position ``position`` (mm)
    from a solved ``beam_fea.BeamSolver`` and return a :class:`JointLoad`
    for checking a bolted splice or flange at that cut.

    Sign convention follows ``beam_fea``: ``N > 0`` tension, ``V > 0`` upward
    shear on the left face, ``M > 0`` sagging (bottom fibre in tension).
    """
    if getattr(solver, "displacements", None) is None:
        raise ValueError("beam_fea solver has no displacements yet. Call solver.solve_static() first.")

    res = solver.calculate_internal_forces(num_points=max(101, 10 * solver.mesh.num_elements + 1))
    s = np.asarray(res["path_positions"], dtype=float)
    if position < s.min() - 1e-9 or position > s.max() + 1e-9:
        raise ValueError(f"position={position} mm is outside beam length [{s.min():.2f}, {s.max():.2f}] mm.")

    N = float(np.interp(position, s, res["axial_forces"]))
    V = float(np.interp(position, s, res["shear_forces"]))
    M = float(np.interp(position, s, res["bending_moments"]))

    # Internal force vector in beam coordinates (right-hand rule with beam_fea's
    # sagging-positive M: M = +Mz on the positive-X face).
    F_beam = np.array([N, V, 0.0], dtype=float)
    M_beam = np.array([0.0, 0.0, M], dtype=float)

    R = _basis_matrix(axis_map, outward_sign=outward_sign)
    F_j = R @ F_beam
    M_j = R @ M_beam

    return JointLoad(
        Fx=float(F_j[0]), Fy=float(F_j[1]), Fz=float(F_j[2]),
        Mx=float(M_j[0]), My=float(M_j[1]), Mz=float(M_j[2]),
        ref=ref,
        name=name or f"beam_fea cut s={position:g} mm",
    )


def check_beam_support(
    solver,
    node: int,
    pattern: BoltPattern,
    fastener: Fastener | Sequence[Fastener],
    plates: Sequence[Plate] = (),
    *,
    axis_map: str = "end_plate",
    outward_sign: int = 1,
    ref: tuple[float, float, float] = (0.0, 0.0, 0.0),
    method: str = "elastic",
    heel_point: Optional[tuple[float, float]] = None,
    heel_angle_deg: float = 0.0,
    factors: DesignFactors = DesignFactors(),
    interaction_exponents: tuple[float, float] = (3.0, 2.0),
) -> JointResult:
    """
    Convenience wrapper: extract the support reaction at ``node`` from a solved
    ``beam_fea.BeamSolver`` and run :func:`analyze_joint`.
    """
    jload = load_from_beam_reaction(
        solver, node, axis_map=axis_map, outward_sign=outward_sign, ref=ref,
    )
    return analyze_joint(
        pattern, jload, fastener, plates=plates,
        method=method, heel_point=heel_point, heel_angle_deg=heel_angle_deg,
        factors=factors, interaction_exponents=interaction_exponents,
    )


def check_beam_splice(
    solver,
    position: float,
    pattern: BoltPattern,
    fastener: Fastener | Sequence[Fastener],
    plates: Sequence[Plate] = (),
    *,
    axis_map: str = "end_plate",
    outward_sign: int = 1,
    ref: tuple[float, float, float] = (0.0, 0.0, 0.0),
    method: str = "elastic",
    heel_point: Optional[tuple[float, float]] = None,
    heel_angle_deg: float = 0.0,
    factors: DesignFactors = DesignFactors(),
    interaction_exponents: tuple[float, float] = (3.0, 2.0),
) -> JointResult:
    """
    Convenience wrapper: extract internal forces at ``position`` from a solved
    ``beam_fea.BeamSolver`` and run :func:`analyze_joint`.
    """
    jload = load_from_beam_cut(
        solver, position, axis_map=axis_map, outward_sign=outward_sign, ref=ref,
    )
    return analyze_joint(
        pattern, jload, fastener, plates=plates,
        method=method, heel_point=heel_point, heel_angle_deg=heel_angle_deg,
        factors=factors, interaction_exponents=interaction_exponents,
    )
