"""
bolt_analysis
=============
Aerospace bolted-joint analysis (Bruhn Ch. D1, Niu Ch. 9, MMPDS Ch. 8).
Units: N, mm, MPa, N*mm.
"""

from .pattern import BoltPattern
from .loads import JointLoad
from .distribution import BoltLoads, distribute_loads, distribute_shear
from .fasteners import Fastener, Plate, FASTENER_MATERIALS, KSI
from .joint import DesignFactors, JointResult, analyze_joint, interaction_factor
from .plotting import plot_joint
from .beam_fea_integration import (
    load_from_beam_reaction,
    load_from_beam_cut,
    check_beam_support,
    check_beam_splice,
)

__all__ = [
    "BoltPattern",
    "JointLoad",
    "BoltLoads",
    "distribute_loads",
    "distribute_shear",
    "Fastener",
    "Plate",
    "FASTENER_MATERIALS",
    "KSI",
    "DesignFactors",
    "JointResult",
    "analyze_joint",
    "interaction_factor",
    "plot_joint",
    "load_from_beam_reaction",
    "load_from_beam_cut",
    "check_beam_support",
    "check_beam_splice",
]
