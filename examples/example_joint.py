"""
Example: Aerospace bolted end-plate check (standalone and optional beam_fea link).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from bolt_analysis import (
    BoltPattern,
    DesignFactors,
    Fastener,
    JointLoad,
    Plate,
    analyze_joint,
    check_beam_support,
)


def main():
    # 2x3 pattern of 10 mm high-strength alloy steel bolts
    pattern = BoltPattern.rectangular(num_x=2, num_y=3, pitch_x=60.0, pitch_y=50.0,
                                      centered=True, name="Wing Rib Bracket")
    fastener = Fastener.from_material(d=10.0, material="alloy_steel_160ksi", pitch=1.5,
                                      threads_in_shear_plane=False)
    plate = Plate(t=6.0, F_bru_15=550.0, F_bru_20=720.0,
                  F_bry_15=460.0, F_bry_20=540.0,
                  F_su=310.0, edge_distance=20.0, name="7075-T6 Flange")

    # Limit load applied at a stand-off height of 80 mm above the faying surface
    load = JointLoad.force_at(Fx=4_000.0, Fy=8_000.0, Fz=5_000.0,
                              point=(15.0, 0.0, 80.0), name="Limit Maneuver Load")

    factors = DesignFactors(ultimate=1.5, fitting=1.15, yield_factor=1.0, prying=1.0)
    result = analyze_joint(pattern, load, fastener, plates=[plate], method="elastic", factors=factors)
    print(result.report())

    # Optional integration with beam_fea (when installed on PYTHONPATH)
    try:
        from beam_fea import BeamSolver, BoundaryConditionSet, LoadCase, Mesh, get_material, rectangular
    except ImportError:
        print("\n[Note] beam_fea not importable in this environment; skipping live FEA integration example.")
        return

    mesh = Mesh.from_path([(0, 0), (1000, 0)], elements_per_segment=10)
    solver = BeamSolver(mesh, get_material("aluminum_7075"), rectangular(width=40, height=80))
    bc = BoundaryConditionSet("Cantilever")
    bc.fixed_support(0)
    lc = LoadCase("Tip Load")
    lc.point_load(node=10, fy=-4_000.0)
    solver.solve_static(lc, bc)

    fea_result = check_beam_support(solver, node=0, pattern=pattern, fastener=fastener,
                                    plates=[plate], factors=factors)
    print("\n--- beam_fea Integration ---")
    print(fea_result.report())


if __name__ == "__main__":
    main()
