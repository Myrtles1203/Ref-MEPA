"""
Figure 10 (Paper Version): Native SNR-Constrained Transfer–Quality Trade-off (Two-Panel).
Reads results/2026-12-26/summary.csv directly from the repository root.

  (a) Exact Match under Matched SNR (n = 30 pairs/level, 95% Wilson CIs, Holm-adjusted McNemar gaps)
  (b) STOI–Transfer Pareto Frontier (Mean STOI vs. Whisper large-v3 Exact Match)

Usage:
  python figures/fig10_native_snr_tradeoff.py          # outputs figures/fig10_native_snr_tradeoff.pdf
  python figures/fig10_native_snr_tradeoff.py --png    # also outputs .png
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from style_utils import FigureStyle, PALETTE, apply_publication_style, finalize_figure


def load_summary(csv_path: Path) -> list[dict]:
    rows = []
    with open(csv_path, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            rows.append(
                {
                    "target_db": int(r["target_db"]),
                    "n_pairs": int(r["n_pairs"]),
                    "both": int(r["both"]),
                    "ref_only": int(r["ref_only"]),
                    "zq_only": int(r["zq_only"]),
                    "neither": int(r["neither"]),
                    "ref_rate": float(r["utlsa_rate_pct"]),
                    "ref_lo": float(r["utlsa_ci_low"]),
                    "ref_hi": float(r["utlsa_ci_high"]),
                    "ref_db": float(r["utlsa_measured_db"]),
                    "ref_stoi": float(r["utlsa_mean_stoi"]),
                    "zq_rate": float(r["zq_rate_pct"]),
                    "zq_lo": float(r["zq_ci_low"]),
                    "zq_hi": float(r["zq_ci_high"]),
                    "zq_db": float(r["zq_measured_db"]),
                    "zq_stoi": float(r["zq_mean_stoi"]),
                    "diff_pp": float(r["difference_pp"]),
                }
            )
    return rows


def draw_panel_snr(ax: plt.Axes, rows: list[dict], title: str) -> None:
    blue = PALETTE["blue_main"]
    red = PALETTE["red_strong"]

    x_ref = np.array([r["ref_db"] for r in rows])
    y_ref = np.array([r["ref_rate"] for r in rows])
    lo_ref = np.array([r["ref_lo"] for r in rows])
    hi_ref = np.array([r["ref_hi"] for r in rows])

    x_zq = np.array([r["zq_db"] for r in rows])
    y_zq = np.array([r["zq_rate"] for r in rows])
    lo_zq = np.array([r["zq_lo"] for r in rows])
    hi_zq = np.array([r["zq_hi"] for r in rows])

    for lvl in [r["target_db"] for r in rows]:
        ax.axvline(lvl, color="#E2E8F0", linestyle=":", linewidth=1.0, zorder=0)

    ax.fill_between(x_ref, lo_ref, hi_ref, color=blue, alpha=0.14, linewidth=0, zorder=1)
    ax.fill_between(x_zq, lo_zq, hi_zq, color=red, alpha=0.13, linewidth=0, zorder=1)

    ax.plot(
        x_ref, y_ref,
        color=blue, lw=2.6, linestyle="-",
        marker="o", markersize=8.5, markerfacecolor="white",
        markeredgecolor=blue, markeredgewidth=2.2,
        zorder=4, clip_on=False,
    )
    ax.plot(
        x_zq, y_zq,
        color=red, lw=2.2, linestyle="--",
        marker="D", markersize=6.8, markerfacecolor=red,
        markeredgecolor="white", markeredgewidth=1.0,
        zorder=5, clip_on=False,
    )

    ref_offsets = {
        4:  (0.0, 6.2, "center"),
        7:  (0.0, 6.2, "center"),
        10: (0.4, 6.2, "left"),
        15: (0.0, 6.2, "center"),
        20: (0.0, 6.5, "center"),
    }
    for r in rows:
        lvl = r["target_db"]
        dx, dy, ha = ref_offsets[lvl]
        txt = "0%" if lvl == 20 else f"{r['ref_rate']:.1f}%"
        col = "#333333" if lvl == 20 else blue
        ax.text(
            r["ref_db"] + dx, r["ref_rate"] + dy, txt,
            fontsize=10.5, fontweight="bold", color=col, ha=ha, va="bottom", zorder=6,
        )

    zq_offsets = {
        4:  (0.0, -6.5, "center"),
        7:  (0.0, -6.2, "center"),
        10: (0.0, -6.2, "center"),
        15: (0.0, -5.8, "center"),
    }
    for r in rows:
        lvl = r["target_db"]
        if lvl == 20:
            continue
        dx, dy, ha = zq_offsets[lvl]
        ax.text(
            r["zq_db"] + dx, r["zq_rate"] + dy, f"{r['zq_rate']:.1f}%",
            fontsize=9.8, fontweight="bold", color=red, ha=ha, va="top", zorder=6,
        )

    sig_stars = {4: "***", 7: "***", 10: "**"}
    for r in rows:
        lvl = r["target_db"]
        if lvl not in sig_stars:
            continue
        x0 = lvl
        y_lo = r["zq_rate"] + 3.5
        y_hi = r["ref_rate"] - 3.5
        ax.annotate(
            "", xy=(x0, y_hi), xytext=(x0, y_lo),
            arrowprops=dict(arrowstyle="<->", color="#475569", lw=1.2, shrinkA=0, shrinkB=0),
            zorder=3,
        )
        ymid = 0.5 * (y_lo + y_hi)
        ax.text(
            x0, ymid, f"+{r['diff_pp']:.1f}{sig_stars[lvl]}",
            fontsize=9.2, fontweight="bold", color="#1E293B",
            ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#CBD5E1", lw=0.8),
            zorder=6,
        )

    ax.axhline(0, color="#CBD5E1", lw=0.9, zorder=0)
    ax.set_title(title, pad=11)
    ax.set_xlabel("Measured SNR (dB, matched per pair)")
    ax.set_ylabel("Whisper large-v3 Exact Match (%)")
    ax.set_xticks([4, 7, 10, 15, 20])
    ax.set_xlim(2.5, 21.4)
    ax.set_ylim(-10.5, 100)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.grid(axis="y", linestyle=":", alpha=0.45, color="#94A3B8", zorder=0)
    ax.set_axisbelow(True)


def draw_panel_stoi_pareto(ax: plt.Axes, rows: list[dict], title: str) -> None:
    blue = PALETTE["blue_main"]
    red = PALETTE["red_strong"]

    x_ref = np.array([r["ref_stoi"] for r in rows])
    y_ref = np.array([r["ref_rate"] for r in rows])
    x_zq = np.array([r["zq_stoi"] for r in rows])
    y_zq = np.array([r["zq_rate"] for r in rows])

    zq4_x, zq4_y = rows[0]["zq_stoi"], rows[0]["zq_rate"]
    ref10_x, ref10_y = rows[2]["ref_stoi"], rows[2]["ref_rate"]
    ax.plot([zq4_x, zq4_x], [zq4_y, ref10_y], color="#64748B", linestyle=":", lw=1.1, zorder=2)
    ax.plot([zq4_x, ref10_x], [zq4_y, zq4_y], color="#64748B", linestyle=":", lw=1.1, zorder=2)
    ax.annotate(
        "", xy=(ref10_x - 0.002, ref10_y - 3.5), xytext=(zq4_x + 0.002, zq4_y + 3.2),
        arrowprops=dict(arrowstyle="->", color=PALETTE["teal"], lw=1.7, connectionstyle="arc3,rad=-0.10"),
        zorder=3,
    )
    ax.annotate(
        "Pareto-dominant:\n+30.0 pp at higher STOI\n(10 dB vs. ZQ 4 dB)",
        xy=(0.752, 34.5), xytext=(0.805, 62.0),
        fontsize=8.8, fontweight="bold", color="#0F5C66", ha="left", va="center",
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#F0FDFA", edgecolor="#99D6DC", lw=0.9),
        arrowprops=dict(arrowstyle="->", color="#42949E", lw=1.1, connectionstyle="arc3,rad=0.14"),
        zorder=6,
    )

    ax.plot(
        x_ref, y_ref,
        color=blue, lw=2.6, linestyle="-",
        marker="o", markersize=8.5, markerfacecolor="white",
        markeredgecolor=blue, markeredgewidth=2.2,
        zorder=4, clip_on=False,
    )
    ax.plot(
        x_zq, y_zq,
        color=red, lw=2.2, linestyle="--",
        marker="D", markersize=6.8, markerfacecolor=red,
        markeredgecolor="white", markeredgewidth=1.0,
        zorder=5, clip_on=False,
    )

    ref_lab = {
        4:  (0.000, 5.8, "center", "bottom"),
        7:  (0.000, 5.8, "center", "bottom"),
        10: (0.006, 5.2, "left",   "bottom"),
        15: (0.008, 5.0, "left",   "bottom"),
        20: (0.000, 7.8, "center", "bottom"),
    }
    for r in rows:
        lvl = r["target_db"]
        dx, dy, ha, va = ref_lab[lvl]
        ax.text(
            r["ref_stoi"] + dx, r["ref_rate"] + dy, f"{lvl} dB",
            fontsize=9.3, fontweight="bold", color=blue, ha=ha, va=va, zorder=6,
        )

    zq_lab = {
        4:  (-0.011,  1.0, "right",  "center"),
        7:  (0.000,  -5.5, "center", "top"),
        10: (0.002,  -5.5, "center", "top"),
        15: (-0.004, -5.2, "center", "top"),
        20: (0.006,  -4.8, "center", "top"),
    }
    for r in rows:
        lvl = r["target_db"]
        dx, dy, ha, va = zq_lab[lvl]
        ax.text(
            r["zq_stoi"] + dx, r["zq_rate"] + dy, f"{lvl} dB",
            fontsize=9.0, fontweight="bold", color=red, ha=ha, va=va, zorder=6,
        )

    ax.text(
        0.97, 0.94, r"Better (cleaner & higher transfer) $\nearrow$",
        transform=ax.transAxes, fontsize=9.2, fontweight="bold",
        color="#475569", ha="right", va="top",
    )

    ax.axhline(0, color="#CBD5E1", lw=0.9, zorder=0)
    ax.set_title(title, pad=11)
    ax.set_xlabel("Mean STOI (higher = more intelligible)")
    ax.set_ylabel("Whisper large-v3 Exact Match (%)")
    ax.set_xlim(0.575, 0.980)
    ax.set_xticks([0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95])
    ax.set_ylim(-10.5, 100)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.grid(True, linestyle=":", alpha=0.45, color="#94A3B8", zorder=0)
    ax.set_axisbelow(True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Draw publication 2-panel native SNR trade-off figure.")
    parser.add_argument("--png", action="store_true", help="Also export 300 DPI PNG alongside PDF.")
    parser.add_argument("--output", type=Path, default=None, help="Optional output stem (without extension).")
    args = parser.parse_args()

    fig_dir = Path(__file__).resolve().parent
    repo_root = fig_dir.parent
    csv_path = repo_root / "results" / "2026-12-26" / "summary.csv"
    rows = load_summary(csv_path)

    apply_publication_style(FigureStyle(font_size=13.5, axes_linewidth=1.9))
    fig, axes = plt.subplots(
        1, 2, figsize=(13.8, 4.75),
        gridspec_kw={"width_ratios": [1.05, 1.05], "wspace": 0.25},
    )

    draw_panel_snr(axes[0], rows, "(a) Exact Match under Matched SNR (n = 30 / level)")
    draw_panel_stoi_pareto(axes[1], rows, "(b) STOI–Transfer Pareto Frontier")

    axes[0].text(
        0.97, 0.94,
        "Across 150 pairs:\n50 Ref-MEPA only · 0 ZQ only",
        transform=axes[0].transAxes, fontsize=9.6, fontweight="bold",
        color="#1E293B", ha="right", va="top",
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.9),
    )

    blue, red = PALETTE["blue_main"], PALETTE["red_strong"]
    shared_handles = [
        Line2D([0], [0], color=blue, lw=2.6, marker="o", markersize=8, markerfacecolor="white",
               markeredgecolor=blue, markeredgewidth=2.1, label="Ref-MEPA (6,000 proxy grads)"),
        Line2D([0], [0], color=red, lw=2.2, ls="--", marker="D", markersize=6.5, markerfacecolor=red,
               markeredgecolor="white", markeredgewidth=0.9, label="ZQ-adapt (6,000 proxy grads)"),
        Patch(facecolor="#94A3B8", alpha=0.22, edgecolor="none",
              label="95% Wilson CI  |  ** p<0.01, *** p<0.001 (Holm McNemar)"),
    ]
    fig.legend(
        handles=shared_handles, loc="upper center", bbox_to_anchor=(0.50, 1.04),
        ncol=3, frameon=False, fontsize=10.8, handlelength=2.4, columnspacing=1.5,
    )

    fig.subplots_adjust(top=0.84, bottom=0.16, left=0.065, right=0.985)
    out_stem = args.output if args.output is not None else (fig_dir / "fig10_native_snr_tradeoff")
    formats = ("pdf", "png") if args.png else ("pdf",)
    saved = finalize_figure(fig, out_stem, formats=formats, dpi=300, pad=0.10)
    print("Saved:", [str(p) for p in saved])


if __name__ == "__main__":
    main()
