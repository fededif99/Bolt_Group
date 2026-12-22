"""
plotting.py
===========
Visualization utilities for bolted joint patterns and analysis results.
"""

from __future__ import annotations

from typing import Optional

import matplotlib.pyplot as plt
import numpy as np

from .joint import JointResult


def plot_joint(result: JointResult, ax=None, show_shear_vectors: bool = True,
               show_margins: bool = False, title: Optional[str] = None):
    """
    Plot a bolted joint pattern colored by tension/compression (or margin of safety),
    with optional in-plane shear force arrows, weighted centroid, and heel line.
    """
    created_fig = False
    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 7))
        created_fig = True
    else:
        fig = ax.figure

    x = result.pattern.x
    y = result.pattern.y
    labels = result.pattern.labels
    bl = result.bolt_loads

    if show_margins:
        vals = result.table["MS_combined"].to_numpy()
        vals_plot = np.where(np.isfinite(vals), vals, np.nan)
        cmap = "RdYlGn"
        vmin = min(-0.5, float(np.nanmin(vals_plot))) if np.any(np.isfinite(vals_plot)) else -0.5
        vmax = max(1.0, float(np.nanmax(vals_plot))) if np.any(np.isfinite(vals_plot)) else 1.0
        cbar_label = "Combined Margin of Safety (MS)"
    else:
        vals_plot = bl.P_signed
        abs_max = float(np.max(np.abs(vals_plot))) if np.max(np.abs(vals_plot)) > 0 else 1.0
        cmap = "coolwarm"
        vmin, vmax = -abs_max, abs_max
        cbar_label = "Out-of-plane load P (+tension / -compression) [N]"

    sc = ax.scatter(x, y, c=vals_plot, cmap=cmap, vmin=vmin, vmax=vmax,
                    s=140, edgecolors="black", linewidths=0.9, zorder=3, label="Fasteners")
    fig.colorbar(sc, ax=ax, shrink=0.8, label=cbar_label)

    # Bolt labels
    for xi, yi, lbl in zip(x, y, labels):
        ax.annotate(lbl, (xi, yi), textcoords="offset points", xytext=(0, 9),
                    ha="center", fontsize=8, fontweight="bold", zorder=4)

    # Shear arrows
    span = max(float(np.ptp(x)), float(np.ptp(y)), 1.0)
    if show_shear_vectors and np.max(bl.Q) > 0:
        q_max = float(np.max(bl.Q))
        scale = 0.22 * span / q_max
        ax.quiver(x, y, bl.Qx * scale, bl.Qy * scale, angles="xy", scale_units="xy",
                  scale=1.0, color="#1f2937", width=0.005, zorder=2, label="Shear Q")

    # Weighted centroid
    xc, yc = bl.centroid
    ax.scatter([xc], [yc], marker="x", s=110, linewidths=2.0, color="magenta", zorder=5, label="Centroid")

    # Heel line (if applicable)
    if "heel_point" in bl.info and "heel_angle_deg" in bl.info:
        x0, y0 = bl.info["heel_point"]
        th = np.radians(bl.info["heel_angle_deg"])
        t = np.array([np.cos(th), np.sin(th)])
        p1 = np.array([x0, y0]) - 0.8 * span * t
        p2 = np.array([x0, y0]) + 0.8 * span * t
        ax.plot([p1[0], p2[0]], [p1[1], p2[1]], linestyle="--", color="black",
                linewidth=1.5, label="Heel line", zorder=1)
        if "C_point" in bl.info:
            cx, cy = bl.info["C_point"]
            ax.scatter([cx], [cy], marker="^", s=100, color="black", zorder=5, label="Heel C")

    ax.set_xlabel("x (mm)")
    ax.set_ylabel("y (mm)")
    ax.set_title(title or f"{result.pattern.name} — {result.load.name} ({bl.method})")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.set_aspect("equal", adjustable="datalim")
    ax.legend(loc="best", fontsize=8)

    if created_fig:
        fig.tight_layout()
    return ax
