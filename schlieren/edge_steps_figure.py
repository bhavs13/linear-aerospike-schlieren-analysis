"""Process figure for the edge definition: pixel columns, band peaks and half-peak outer edges,
and straight-line fits, drawn from the outputs of e4_all.py.
"""
import json
import numpy as np
from pathlib import Path
from PIL import Image
from scipy.ndimage import gaussian_filter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import final_runs as F
from e4_all import trace, fit, LEVEL, MIN_PEAK_FRAC

BASE = Path(__file__).parent
NAME = "1699"

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["cmr10"], "font.size": 16,
    "mathtext.fontset": "cm", "axes.unicode_minus": False,
    "savefig.dpi": 300, "axes.linewidth": 0.8,
    "xtick.direction": "in", "ytick.direction": "in",
})

# --- setup identical to e4_all.run() -------------------------------
sub, flow, _, sess = F.CASES[NAME]
out = BASE/sub if sub else BASE
mmppx = F.MMPPX_OVERRIDE.get(NAME, F.SESS[sess]["mmppx"])
marks = json.loads((out/"geometry_marks.json").read_text())
fsx, fsy = F.FLOW_SHIFT.get(NAME, (0, 0))
xb = marks["spike_base_x"] + fsx
yb = 0.5*(marks["spike_base_top"][1] + marks["spike_base_bottom"][1]) + fsy
files = sorted((F.FRAMES_ROOT/f"mvi{NAME}_frames").glob("f*.png"))

energy = np.load(out/"energy.npy")
on = np.where(energy > 0.3*np.percentile(energy, 95))[0]
off0, off1 = 0, max(int(on.min()) - 6, 5)
mean_p = out/"mean_flowon.npy"
mean_on = np.load(mean_p if mean_p.exists() else out/"mean.npy")
off = np.zeros_like(mean_on)
for i in range(off0, off1):
    off += np.asarray(Image.open(files[i]), float)
dI = gaussian_filter(mean_on - off/(off1 - off0), 3.0)

H, W = dI.shape
x0 = int(round(xb)) + 55
x1 = min(int(round(xb)) + 880, W - 70)
xs = np.arange(x0, x1)
ycb = int(round(yb))
y0c, y1c = max(ycb - 320, 5), min(ycb + 320, H - 5)
amp = np.percentile(np.abs(dI[y0c:y1c, x0:x1]), 99)
xf0 = int(round(xb)) + 80

# --- production detections -----------------------------------------
up = trace(dI, xs, (y0c, ycb - 10), "up", amp, LEVEL)
lo = trace(dI, xs, (ycb + 10, y1c), "down", amp, LEVEL)
su = fit(up, xs, xf0)
sl = fit(lo, xs, xf0)
ang_u = np.degrees(np.arctan(-su[0]))
ang_l = np.degrees(np.arctan(sl[0]))

_res = json.loads((out/"e4_results.json").read_text())
print(f"[rerun]  upper {ang_u:+.2f}  lower {ang_l:+.2f}")
if _res.get("upper_deg") is not None:
    _mu = -np.tan(np.radians(_res["upper_deg"]))
    _m = np.isfinite(up) & (xs >= xf0)
    su = (_mu, float(np.median(up[_m] - _mu*xs[_m])))
    ang_u = _res["upper_deg"]
if _res.get("lower_deg") is not None:
    _ml = np.tan(np.radians(_res["lower_deg"]))
    _m = np.isfinite(lo) & (xs >= xf0)
    sl = (_ml, float(np.median(lo[_m] - _ml*xs[_m])))
    ang_l = _res["lower_deg"]
print(f"[frozen] upper {ang_u:+.2f}  lower {ang_l:+.2f}")


def peaks(yreg):
    """Per-column |Delta I| band-peak location inside y-region."""
    y0, y1 = yreg
    p = np.full(len(xs), np.nan)
    for j, x in enumerate(xs):
        col = np.abs(dI[y0:y1, x])
        k = int(np.argmax(col))
        if col[k] >= MIN_PEAK_FRAC*amp:
            p[j] = y0 + k
    return p


pk_u = peaks((y0c, ycb - 10))
pk_l = peaks((ycb + 10, y1c))

mmx = lambda p: (p - xb)*mmppx
mmy = lambda p: (yb - p)*mmppx
v = np.percentile(np.abs(dI[y0c:y1c, x0:x1]), 99.5)

C_PK = "#2ca02c"   # band peak
C_UP = "#d62728"   # upper outer edge (matches E4 figures)
C_LO = "#1f77b4"   # lower outer edge

fig, axes = plt.subplots(3, 1, figsize=(10.2, 12.6), sharex=True)
for ax in axes:
    ax.imshow(dI[y0c:y1c, :], cmap="RdBu_r", vmin=-v, vmax=v,
              extent=[mmx(0), mmx(W), mmy(y1c), mmy(y0c)])
    ax.set_xlim(mmx(x0 - 110), mmx(x1 + 60))
    ax.set_ylim(mmy(y1c), mmy(y0c))
    ax.set_ylabel(r"$y\,\mathrm{[mm]}$")
axes[-1].set_xlabel(r"$(x-x_b)\,\mathrm{[mm]}$")

# (a) example columns: broad bands standing in for the 1-px columns
edges_px = np.arange(x0, x1 + 1, 118)
for i in range(len(edges_px) - 1):
    a, b = edges_px[i], edges_px[i + 1]
    if i % 2 == 0:
        axes[0].axvspan(mmx(a), mmx(b), color="k", alpha=0.10, lw=0)
    axes[0].axvline(mmx(a), color="k", lw=0.7, alpha=0.55)
axes[0].axvline(mmx(edges_px[-1]), color="k", lw=0.7, alpha=0.55)
axes[0].text(0.985, 0.955, "ARH-140", transform=axes[0].transAxes,
             ha="right", va="top", fontsize=14,
             bbox=dict(fc="white", ec="none", alpha=0.85, pad=2))

# (b) per-column band peaks + half-peak outer edges (subsampled markers)
ss = slice(None, None, 14)
axes[1].plot(mmx(xs[ss]), mmy(pk_u[ss]), "o", ms=4.5, mfc="none",
             mec=C_PK, mew=1.4)
axes[1].plot(mmx(xs[ss]), mmy(pk_l[ss]), "o", ms=4.5, mfc="none",
             mec=C_PK, mew=1.4, label=r"band peak of $|\Delta\bar I|$")
axes[1].plot(mmx(xs[ss]), mmy(up[ss]), "o", ms=4.5, color=C_UP,
             mec="w", mew=0.5, label="upper outer edge (half peak)")
axes[1].plot(mmx(xs[ss]), mmy(lo[ss]), "o", ms=4.5, color=C_LO,
             mec="w", mew=0.5, label="lower outer edge (half peak)")

# (c) straight-line fits over the fit range
axes[2].plot(mmx(xs), mmy(up), ".", ms=1.6, color=C_UP, alpha=0.55)
axes[2].plot(mmx(xs), mmy(lo), ".", ms=1.6, color=C_LO, alpha=0.55)
xf = np.array([xf0, x1])
axes[2].plot(mmx(xf), mmy(su[0]*xf + su[1]), "-", lw=2.0, color=C_UP,
             label=rf"upper fit: {ang_u:+.1f}$^\circ$")
axes[2].plot(mmx(xf), mmy(sl[0]*xf + sl[1]), "-", lw=2.0, color=C_LO,
             label=rf"lower fit: {ang_l:+.1f}$^\circ$")
axes[2].axvline(mmx(xf0), color="k", lw=0.8, ls=":")
axes[2].axvline(mmx(x1), color="k", lw=0.8, ls=":")
axes[2].plot([0], [0], marker="v", ms=9, color="limegreen", mec="k",
             label=r"$x_b$")
axes[2].legend(loc="lower left", frameon=False, fontsize=12,
               handletextpad=0.3)

for ax, m in zip(axes, ["(a)", "(b)", "(c)"]):
    ax.text(0.012, 0.96, m, transform=ax.transAxes, ha="left", va="top",
            fontsize=15, bbox=dict(fc="white", ec="none", alpha=0.85, pad=2))

fig.subplots_adjust(hspace=0.08, left=0.08, right=0.90, top=0.99, bottom=0.05)
cb = fig.colorbar(axes[0].images[0], ax=axes, fraction=0.025, pad=0.02,
                  shrink=0.72, label=r"$\Delta\bar I$")
cb.locator = plt.MaxNLocator(4)
cb.update_ticks()
fig.savefig(out/"edge_steps.png", bbox_inches="tight")
print(f"edge_steps.png  upper {ang_u:+.2f}  lower {ang_l:+.2f}  "
      f"(production e4: check against e4_results.json)")
print(json.loads((out/"e4_results.json").read_text()))
