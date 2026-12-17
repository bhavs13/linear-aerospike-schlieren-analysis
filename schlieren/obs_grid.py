"""Observation grid: background-subtracted mean schlieren fields of nine records, three per model.
"""
import json
import numpy as np
from pathlib import Path
from PIL import Image
from scipy.ndimage import gaussian_filter
import matplotlib.pyplot as plt

import sys
VP = Path(__file__).parent
sys.path.insert(0, str(VP))
import final_runs as F
import e4_all as E

FIGDIR = VP / "figures"
FIGDIR.mkdir(exist_ok=True)

# per spike: (low, mid, high) by delivered mdot from F.MDOT
PICK = {
    "A": ["1722", "1712", "1710"],   # 21.0 / 43.3 / 68.3 g/s
    "B": ["1648", "1640", "1647"],   # 26.2 / 36.7 / 43.8 g/s
    "C": ["1704", "1701", "1699"],   # 31.9 / 51.9 / 56.8 g/s
}
XW = (-5.0, 30.0)     # mm from spike base, common to every panel
YW = 13.0             # +/- mm about the base centerline

plt.rcParams.update({
    "font.family": "serif", "font.size": 15, "mathtext.fontset": "dejavuserif",
    "savefig.dpi": 300, "axes.linewidth": 0.8,
    "xtick.direction": "in", "ytick.direction": "in",
})


def delta_i(name):
    sub, _, _, sess = F.CASES[name]
    out = VP/sub
    mmppx = F.MMPPX_OVERRIDE.get(name, F.SESS[sess]["mmppx"])
    marks = json.loads((out/"geometry_marks.json").read_text())
    fsx, fsy = F.FLOW_SHIFT.get(name, (0, 0))
    xb = marks["spike_base_x"] + fsx
    yb = 0.5*(marks["spike_base_top"][1] + marks["spike_base_bottom"][1]) + fsy
    files = sorted((F.FRAMES_ROOT/f"mvi{name}_frames").glob("f*.png"))
    energy = np.load(out/"energy.npy")
    on = np.where(energy > 0.3*np.percentile(energy, 95))[0]
    off0, off1 = E.PREFLOW_OVERRIDE.get(name, (0, max(int(on.min()) - 6, 5)))
    mean_p = out/"mean_flowon.npy"
    mean_on = np.load(mean_p if mean_p.exists() else out/"mean.npy")
    off = np.zeros_like(mean_on)
    for i in range(off0, off1):
        off += np.asarray(Image.open(files[i]), float)
    dI = gaussian_filter(mean_on - off/(off1 - off0), 3.0)
    return dI, xb, yb, mmppx


def main():
    fig, axes = plt.subplots(3, 3, figsize=(10.4, 8.6),
                             sharex=True, sharey=True)
    for r, spike in enumerate("ABC"):
        for c, name in enumerate(PICK[spike]):
            ax = axes[r, c]
            dI, xb, yb, mmppx = delta_i(name)
            H, W = dI.shape
            px0 = max(int(round(xb + XW[0]/mmppx)), 0)
            px1 = min(int(round(xb + XW[1]/mmppx)), W)
            py0 = max(int(round(yb - YW/mmppx)), 0)
            py1 = min(int(round(yb + YW/mmppx)), H)
            sub = dI[py0:py1, px0:px1]
            v = np.percentile(np.abs(sub), 99)
            ax.imshow(sub, cmap="RdBu_r", vmin=-v, vmax=v, aspect="equal",
                      extent=[(px0 - xb)*mmppx, (px1 - xb)*mmppx,
                              (yb - py1)*mmppx, (yb - py0)*mmppx])
            md = F.MDOT[name]
            model = {"A": "ARL", "B": "ARM", "C": "ARH"}[spike]
            ax.text(0.03, 0.95, rf"{model}: $\dot m={md:.0f}$ g/s",
                    transform=ax.transAxes, ha="left", va="top",
                    fontsize=13,
                    bbox=dict(fc="white", ec="none", alpha=0.85, pad=2))
            ax.set_xlim(*XW)
            ax.set_ylim(-YW, YW)
            if r == 2:
                ax.set_xlabel(r"$(x-x_b)\,\mathrm{[mm]}$")
            if c == 0:
                ax.set_ylabel(r"$y\,\mathrm{[mm]}$")
            print(f"  panel {spike}{c}: MVI_{name} mdot {md:.1f} "
                  f"setpt {F.SETPT[name]}")
    fig.tight_layout()
    fig.savefig(FIGDIR/"obs_grid.png", bbox_inches="tight")
    plt.close(fig)
    print(f"[figure] {FIGDIR/'obs_grid.png'}")


if __name__ == "__main__":
    main()
