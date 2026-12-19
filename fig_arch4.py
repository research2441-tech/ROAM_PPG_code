"""fig_arch4.py — ROAM-PPG architecture diagram (grayscale)."""
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

plt.rcParams.update({"font.family": "DejaVu Sans"})
FS = 6.0
LS = 0.24


def box(ax, x, y, w, h, lines, fc="white"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.06", fc=fc, ec="black", lw=0.8))
    n = len(lines)
    for i, s in enumerate(lines):
        yy = y + h / 2 + (n - 1) * LS / 2 - i * LS
        ax.text(x + w / 2, yy, s, ha="center", va="center", fontsize=FS, fontweight="bold" if i == 0 else "normal")


def arrow(ax, pts, dashed=False):
    ls = (0, (3, 2)) if dashed else "solid"
    for (x0, y0), (x1, y1) in zip(pts[:-2], pts[1:-1]):
        ax.plot([x0, x1], [y0, y1], color="black", lw=0.8, linestyle=ls, solid_capstyle="butt")
    (x0, y0), (x1, y1) = pts[-2], pts[-1]
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", lw=0.8, color="black", mutation_scale=7, linestyle=ls, shrinkA=0, shrinkB=0))


def label(ax, x, y, s, **kw):
    ax.text(x, y, s, fontsize=5.6, style="italic", ha=kw.pop("ha", "left"), va="center", **kw)


def main(out):
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ax.set_xlim(0, 14.4)
    ax.set_ylim(0, 9.2)
    ax.axis("off")
    for (y0, h, title) in ((5.05, 4.05, "A   Training on the available domains"),
                           (0.1, 4.75, "B   Deployment in an unseen domain")):
        ax.add_patch(FancyBboxPatch((0.1, y0), 14.2, h, boxstyle="round,pad=0.02,rounding_size=0.1",
                                    fc="#f2f2f2", ec="#8c8c8c", lw=0.6))
        ax.text(0.3, y0 + h - 0.28, title, fontsize=6.8, fontweight="bold", va="center")
    # ---------------- training row
    yT, hT = 5.55, 2.6
    box(ax, 0.3, yT, 2.45, hT, ["Measured CSI ratio", "H1/H2, 16 subcarriers", "training domains", "nominal R, θ known"])
    box(ax, 3.15, yT, 3.1, hT, ["Reflection-geometry", "augmentation", "R → R′,  θ → θ′", "gain (R/R′)²·cos θ′/cos θ",
                                 "new room, radial motion", "noise power restored"], fc="#d9d9d9")
    box(ax, 6.65, yT, 2.45, hT, ["Motion-separation", "front end", "circle fit", "unwrapped phase", "1.2-s running median",
                                "macro  |  micro"])
    box(ax, 9.45, yT, 2.6, hT, ["Synthesis network", "dilated encoder", "+ 1-D U-Net", "batch normalisation"])
    box(ax, 12.4, yT, 1.75, hT, ["Loss", "MSE to the", "finger PPG", "(8-s window)"])
    yc = yT + hT / 2
    for x0, x1 in ((2.75, 3.15), (6.25, 6.65), (9.1, 9.45), (12.05, 12.4)):
        arrow(ax, [(x0, yc), (x1, yc)])
    # ---------------- deployment row
    yD, hD = 3.05, 1.2
    box(ax, 0.3, yD, 2.45, hD, ["Unlabelled session", "4 min, new domain"])
    box(ax, 6.65, yD, 2.45, hD, ["Motion-separation", "front end"])
    box(ax, 9.45, yD, 2.6, hD, ["Synthesis network", "BN statistics + affine"])
    box(ax, 12.4, yD, 1.75, hD, ["PPG twin", "HR, IBI,", "usable windows"])
    yc2 = yD + hD / 2
    arrow(ax, [(2.75, yc2), (6.65, yc2)])
    arrow(ax, [(9.1, yc2), (9.45, yc2)])
    arrow(ax, [(12.05, yc2), (12.4, yc2)])
    arrow(ax, [(10.75, yT), (10.75, yD + hD)], dashed=True)
    label(ax, 10.9, 4.65, "trained weights")
    # ---------------- adaptation loop
    yB, hB = 0.85, 1.35
    box(ax, 3.15, yB, 3.1, hB, ["Periodicity-consistency", "safeguard", "locked to respiration?", "mask, revert and stop"])
    box(ax, 6.65, yB, 2.45, hB, ["Macro channel", "respiration rate f_r", "(model-free)"])
    box(ax, 9.45, yB, 2.6, hB, ["Test-time adaptation", "cardiac-band entropy", "+ respiration penalty"], fc="#d9d9d9")
    arrow(ax, [(7.875, yD), (7.875, yB + hB)])
    arrow(ax, [(6.65, yB + hB / 2), (6.25, yB + hB / 2)])
    label(ax, 6.45, yB + hB / 2 + 0.2, "f_r", ha="center")
    arrow(ax, [(13.275, yD), (13.275, yB + hB / 2), (12.05, yB + hB / 2)], dashed=True)
    label(ax, 13.4, 2.5, "outputs")
    arrow(ax, [(10.75, yB + hB), (10.75, yD)], dashed=True)
    label(ax, 10.9, 2.62, "update BN only")
    arrow(ax, [(4.7, yB), (4.7, 0.42), (10.75, 0.42), (10.75, yB)], dashed=True)
    label(ax, 7.875, 0.27, "accept / revert", ha="center")
    fig.savefig(out, dpi=400, bbox_inches="tight")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "fig_arch.png")
