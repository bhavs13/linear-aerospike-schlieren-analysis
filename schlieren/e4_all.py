"""Plume-boundary extraction on the background-subtracted mean field.

Per-column band peaks, half-peak outer edges, straight-line boundary fits, and the edge-level
sensitivity sweep. Uses the record registry of final_runs.py.
Writes e4_results.json and the E4 figure into each MVI_nnnn folder.

Usage: python e4_all.py [record numbers]
"""
import json
import sys
import numpy as np
from pathlib import Path
from PIL import Image
from scipy.ndimage import gaussian_filter, median_filter
import matplotlib.pyplot as plt

import final_runs as F

BASE = Path(__file__).parent
LEVEL = 0.5
MIN_PEAK_FRAC = 0.15
# pre-flow frame range override: 1710 has spurious energy spikes from
# frame ~2 (naive off_end = 5 frames, some contaminated); quiet frames
# just before its late run (sustained onset 2695) are the honest I_off.
PREFLOW_OVERRIDE = {"1710": (2300, 2650)}

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["cmr10"], "font.size": 16,
    "mathtext.fontset": "cm", "axes.unicode_minus": False,
    "savefig.dpi": 300, "axes.linewidth": 0.8,
    "xtick.direction": "in", "ytick.direction": "in",
})

MODEL = {"A": "ARL", "B": "ARM", "C": "ARH"}


def case_id(name):
    return f"{MODEL[F.CASES[name][3]]}-{F.SETPT[name]}"


def trace(dI, xs, yreg, mode, amp, level):
    """Outer edge per column inside y-region (y0,y1). mode 'up'|'down'."""
    y0, y1 = yreg
    e = np.full(len(xs), np.nan)
    for j, x in enumerate(xs):
        col = np.abs(dI[y0:y1, x])
        k = int(np.argmax(col))
        pk = col[k]
        if pk < MIN_PEAK_FRAC*amp:
            continue
        tgt = level*pk
        i = k
        if mode == "up":
            while i > 0 and col[i] > tgt:
                i -= 1
            if i > 0:
                e[j] = y0 + i
        else:
            while i < len(col)-1 and col[i] > tgt:
                i += 1
            if i < len(col)-1:
                e[j] = y0 + i
    return e


def fit(tr, xs, xf0):
    m = np.isfinite(tr) & (xs >= xf0)
    if m.sum() < 40:
        return np.nan, np.nan
    t = median_filter(tr[m], size=9, mode="nearest")
    return tuple(np.polyfit(xs[m], t, 1))


def run(name, save=True, frozen=False):
    sub, flow, _, sess = F.CASES[name]
    out = BASE/sub if sub else BASE
    mmppx = F.MMPPX_OVERRIDE.get(name, F.SESS[sess]["mmppx"])
    marks = json.loads((out/"geometry_marks.json").read_text())
    fsx, fsy = F.FLOW_SHIFT.get(name, (0, 0))
    xb = marks["spike_base_x"] + fsx
    yb = 0.5*(marks["spike_base_top"][1] + marks["spike_base_bottom"][1]) + fsy
    files = sorted((F.FRAMES_ROOT/f"mvi{name}_frames").glob("f*.png"))

    energy = np.load(out/"energy.npy")
    on = np.where(energy > 0.3*np.percentile(energy, 95))[0]
    if name in PREFLOW_OVERRIDE:
        off0, off1 = PREFLOW_OVERRIDE[name]
    else:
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

    def angles(level):
        up = trace(dI, xs, (y0c, ycb - 10), "up", amp, level)
        lo = trace(dI, xs, (ycb + 10, y1c), "down", amp, level)
        su = fit(up, xs, xf0)
        sl = fit(lo, xs, xf0)
        au = np.degrees(np.arctan(-su[0])) if np.isfinite(su[0]) else np.nan
        al = np.degrees(np.arctan(sl[0])) if np.isfinite(sl[0]) else np.nan
        return up, lo, su, sl, au, al

    up, lo, su, sl, ang_u, ang_l = angles(LEVEL)
    sens = {lv: angles(lv)[4:] for lv in (0.4, 0.5, 0.6)}
    print(f"MVI_{name} [{sess}]: upper {ang_u:+6.2f}, lower {ang_l:+6.2f}   "
          f"sens 0.4/0.5/0.6: "
          f"u {sens[0.4][0]:+.1f}/{sens[0.5][0]:+.1f}/{sens[0.6][0]:+.1f}  "
          f"l {sens[0.4][1]:+.1f}/{sens[0.5][1]:+.1f}/{sens[0.6][1]:+.1f}")

    res_p = out/"e4_results.json"
    if frozen and res_p.exists():
        res = json.loads(res_p.read_text())
        if res.get("upper_deg") is not None:
            su_m = -np.tan(np.radians(res["upper_deg"]))
            m = np.isfinite(up) & (xs >= xf0)
            su = (su_m, float(np.median(up[m] - su_m*xs[m])))
            ang_u = res["upper_deg"]
        if res.get("lower_deg") is not None:
            sl_m = np.tan(np.radians(res["lower_deg"]))
            m = np.isfinite(lo) & (xs >= xf0)
            sl = (sl_m, float(np.median(lo[m] - sl_m*xs[m])))
            ang_l = res["lower_deg"]
        print(f"          [frozen] drawing upper {ang_u:+.2f}, "
              f"lower {ang_l:+.2f}")

    mmx = lambda p: (p - xb)*mmppx
    mmy = lambda p: (yb - p)*mmppx
    v = np.percentile(np.abs(dI[y0c:y1c, x0:x1]), 99.5)
    # publication figure: fit lines only; detected traces go to the _QC copy
    for show_trace, fname in ((False, "E4_delta_mean_edges.png"),
                              (True, "E4_delta_mean_edges_QC.png")):
        _e4_fig(dI, xs, up, lo, su, sl, ang_u, ang_l, xf0, x1, x0,
                y0c, y1c, W, mmx, mmy, v, name, out, show_trace, fname)

    if not save:
        return
    (out/"e4_results.json").write_text(json.dumps(dict(
        video=f"MVI_{name}", upper_deg=None if np.isnan(ang_u) else round(ang_u, 2),
        lower_deg=None if np.isnan(ang_l) else round(ang_l, 2),
        sens={str(k): [None if np.isnan(a) else round(a, 2) for a in vv]
              for k, vv in sens.items()},
        fit_x=[xf0, x1], geometry="manual marks"), indent=2))


def _e4_fig(dI, xs, up, lo, su, sl, ang_u, ang_l, xf0, x1, x0,
            y0c, y1c, W, mmx, mmy, v, name, out, show_trace, fname):
    fig, ax = plt.subplots(figsize=(10.2, 5.4))
    ax.imshow(dI[y0c:y1c, :], cmap="RdBu_r", vmin=-v, vmax=v,
              extent=[mmx(0), mmx(W), mmy(y1c), mmy(y0c)])
    if show_trace:
        ax.plot(mmx(xs), mmy(up), ".", ms=1.2, color="#d62728")
        ax.plot(mmx(xs), mmy(lo), ".", ms=1.2, color="#1f77b4")
    xf = np.array([xf0, x1])
    if np.isfinite(su[0]):
        ax.plot(mmx(xf), mmy(su[0]*xf + su[1]), "-", lw=1.5, color="#d62728",
                label=rf"upper outer: {ang_u:+.1f}$^\circ$")
    if np.isfinite(sl[0]):
        ax.plot(mmx(xf), mmy(sl[0]*xf + sl[1]), "-", lw=1.5, color="#1f77b4",
                label=rf"lower outer: {ang_l:+.1f}$^\circ$")
    ax.plot([0], [0], marker="v", ms=8, color="limegreen", mec="k",
            label=r"$x_b$")
    ax.axvline(mmx(xf0), color="k", lw=0.7, ls=":")
    ax.axvline(mmx(x1), color="k", lw=0.7, ls=":")
    ax.set_xlim(mmx(x0 - 110), mmx(x1 + 60))
    ax.set_ylim(mmy(y1c), mmy(y0c))
    ax.set_xlabel(r"$(x-x_b)\,\mathrm{[mm]}$")
    ax.set_ylabel(r"$y\,\mathrm{[mm]}$")
    ax.text(0.985, 0.965, case_id(name), transform=ax.transAxes,
            ha="right", va="top", fontsize=14,
            bbox=dict(fc="white", ec="none", alpha=0.85, pad=2))
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, -0.13), ncol=3,
              frameon=False, fontsize=13)
    cb = fig.colorbar(ax.images[0], ax=ax, fraction=0.03, shrink=0.72,
                      label=r"$\Delta\bar I$")
    cb.locator = plt.MaxNLocator(4)
    cb.update_ticks()
    fig.savefig(out/fname, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    names = sys.argv[1:] if len(sys.argv) > 1 else list(F.CASES)
    for n in names:
        run(n)
