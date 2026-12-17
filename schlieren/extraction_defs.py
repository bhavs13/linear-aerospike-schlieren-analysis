"""Process figure for the extraction definitions, drawn from the outputs of e4_all.py and final_runs.py.
"""
import json
import numpy as np
from pathlib import Path
from PIL import Image
from scipy.ndimage import gaussian_filter, gaussian_filter1d
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

import sys
VP = Path(__file__).parent
sys.path.insert(0, str(VP))
import final_runs as F
import e4_all as E

FIGDIR = VP / "figures"
FIGDIR.mkdir(exist_ok=True)
NAME = "1701"
X_PROFILE_MM = 40.0     # station for the profile panel / W arrow

plt.rcParams.update({
    "font.family": "serif", "font.size": 15, "mathtext.fontset": "dejavuserif",
    "savefig.dpi": 300, "axes.linewidth": 0.8,
    "xtick.direction": "in", "ytick.direction": "in",
})


def main():
    sub, flow, _, sess = F.CASES[NAME]
    out = VP/sub
    mmppx = F.MMPPX_OVERRIDE.get(NAME, F.SESS[sess]["mmppx"])
    ht = F.SESS[sess]["ht"]
    marks = json.loads((out/"geometry_marks.json").read_text())
    xb = marks["spike_base_x"]
    yb = 0.5*(marks["spike_base_top"][1] + marks["spike_base_bottom"][1])

    files = sorted((F.FRAMES_ROOT/f"mvi{NAME}_frames").glob("f*.png"))
    energy = np.load(out/"energy.npy")
    on = np.where(energy > 0.3*np.percentile(energy, 95))[0]
    off0, off1 = E.PREFLOW_OVERRIDE.get(NAME, (0, max(int(on.min()) - 6, 5)))
    mean_on = np.load(out/"mean_flowon.npy")
    off = np.zeros_like(mean_on)
    for i in range(off0, off1):
        off += np.asarray(Image.open(files[i]), float)
    dI = gaussian_filter(mean_on - off/(off1 - off0), 3.0)

    # ── production edge construction (e4_all, level 0.5) ──
    H, W = dI.shape
    x0 = int(round(xb)) + 55
    x1 = min(int(round(xb)) + 880, W - 70)
    xs = np.arange(x0, x1)
    ycb = int(round(yb))
    y0c, y1c = max(ycb - 320, 5), min(ycb + 320, H - 5)
    amp = np.percentile(np.abs(dI[y0c:y1c, x0:x1]), 99)
    xf0 = int(round(xb)) + 80
    up = E.trace(dI, xs, (y0c, ycb - 10), "up", amp, 0.5)
    lo = E.trace(dI, xs, (ycb + 10, y1c), "down", amp, 0.5)
    su = E.fit(up, xs, xf0)
    sl = E.fit(lo, xs, xf0)
    ang_u = np.degrees(np.arctan(-su[0]))
    ang_l = np.degrees(np.arctan(sl[0]))
    res = json.loads((out/"e4_results.json").read_text())
    print(f"[rerun] upper {ang_u:+.2f} lower {ang_l:+.2f}  "
          f"[frozen] upper +{res['upper_deg']:.2f} lower +{res['lower_deg']:.2f}")
    su_m = -np.tan(np.radians(res["upper_deg"]))
    sl_m = np.tan(np.radians(res["lower_deg"]))
    m_u = np.isfinite(up) & (xs >= xf0)
    m_l = np.isfinite(lo) & (xs >= xf0)
    su = (su_m, float(np.median(up[m_u] - su_m*xs[m_u])))
    sl = (sl_m, float(np.median(lo[m_l] - sl_m*xs[m_l])))
    ang_u = res["upper_deg"]
    ang_l = res["lower_deg"]

    mmx = lambda p: (p - xb)*mmppx
    mmy = lambda p: (yb - p)*mmppx

    # profile station
    xp = int(round(xb + X_PROFILE_MM/mmppx))
    jp = xp - x0
    col = np.abs(dI[y0c:y1c, xp])
    yy = np.arange(y0c, y1c)
    ku = y0c + int(np.argmax(np.abs(dI[y0c:ycb - 10, xp])))
    kl = (ycb + 10) + int(np.argmax(np.abs(dI[ycb + 10:y1c, xp])))
    pk_u, pk_l = abs(dI[ku, xp]), abs(dI[kl, xp])

    # ── vortex-path panel data (final_runs production output) ──
    cfg = json.loads((out/"strip_cfg.json").read_text())
    vx0, vx1 = cfg["window_x"]
    vxs = np.arange(vx0, vx1)
    vys = np.polyval(cfg["quad_coeffs"], vxs)
    lam_px = cfg["lam_px"]
    lam_mm = lam_px*mmppx
    f0, f1 = cfg["flow_frames"]
    fi = f0 + (f1 - f0)//3
    fr = np.asarray(Image.open(files[fi]), float) - mean_on
    d = gaussian_filter(fr - gaussian_filter1d(fr, 40, axis=1), 2)
    ds = float(np.mean(np.hypot(1.0, np.gradient(vys))))
    s_marks = np.arange(0, len(vxs)*ds, lam_px)

    # ── figure ──
    fig = plt.figure(figsize=(9.6, 9.2))
    gs = GridSpec(2, 2, height_ratios=[1.05, 1.0], width_ratios=[1.0, 1.55],
                  hspace=0.30, wspace=0.22)

    # (a) field + edges + fits + W
    ax = fig.add_subplot(gs[0, :])
    v = np.percentile(np.abs(dI[y0c:y1c, x0:x1]), 99.5)
    ax.imshow(dI[y0c:y1c, :], cmap="RdBu_r", vmin=-v, vmax=v,
              extent=[mmx(0), mmx(W), mmy(y1c), mmy(y0c)])
    ax.plot(mmx(xs), mmy(up), ".", ms=1.2, color="#d62728")
    ax.plot(mmx(xs), mmy(lo), ".", ms=1.2, color="#1f77b4")
    xf = np.array([xf0, x1])
    ax.plot(mmx(xf), mmy(su[0]*xf + su[1]), "-", lw=1.6, color="#d62728")
    ax.plot(mmx(xf), mmy(sl[0]*xf + sl[1]), "-", lw=1.6, color="#1f77b4")
    ax.text(mmx(x1) + 1.5, mmy(su[0]*x1 + su[1]), rf"$+{ang_u:.1f}^\circ$",
            color="#d62728", fontsize=12, va="center",
            bbox=dict(fc="white", ec="none", alpha=0.8, pad=1.5))
    ax.text(mmx(x1) + 1.5, mmy(sl[0]*x1 + sl[1]), rf"$+{ang_l:.1f}^\circ$",
            color="#1f77b4", fontsize=12, va="center",
            bbox=dict(fc="white", ec="none", alpha=0.8, pad=1.5))
    ax.axvline(mmx(xf0), color="k", lw=0.7, ls=":")
    ax.axvline(mmx(x1), color="k", lw=0.7, ls=":")
    # W arrow at the profile station, between detected edges
    yu_mm, yl_mm = mmy(up[jp]), mmy(lo[jp])
    ax.annotate("", xy=(X_PROFILE_MM, yu_mm), xytext=(X_PROFILE_MM, yl_mm),
                arrowprops=dict(arrowstyle="<->", color="k", lw=1.4))
    ax.text(X_PROFILE_MM + 1.2, 0.5*(yu_mm + yl_mm), r"$W(x)$",
            fontsize=12, va="center")
    ax.axvline(X_PROFILE_MM, color="#2ca02c", lw=0.9, ls="--", alpha=0.8)
    ax.plot([0], [0], marker="v", ms=8, color="limegreen", mec="k")
    ax.text(-2.0, 1.8, r"$x_b$", fontsize=12, ha="right", va="center",
            bbox=dict(fc="white", ec="none", alpha=0.8, pad=1.5))
    ax.set_xlim(mmx(x0 - 110), mmx(x1 + 60))
    ax.set_ylim(mmy(y1c), mmy(y0c))
    ax.set_xlabel(r"$(x-x_b)\,\mathrm{[mm]}$")
    ax.set_ylabel(r"$y\,\mathrm{[mm]}$")
    ax.text(0.012, 0.96, "(a)", transform=ax.transAxes, ha="left",
            va="top", fontsize=14, bbox=dict(fc="white", ec="none", alpha=0.85, pad=2))

    # (b) column profile: half-max construction
    axb = fig.add_subplot(gs[1, 0])
    axb.plot(col/amp, mmy(yy), lw=1.1, color="#333333")
    for k, pk, cc in ((ku, pk_u, "#d62728"), (kl, pk_l, "#1f77b4")):
        axb.plot(abs(dI[k, xp])/amp, mmy(k), "o", ms=6, mfc="white",
                 mec=cc, mew=1.4)
        axb.axvline(0.5*pk/amp, color=cc, lw=0.9, ls="--", alpha=0.75)
    eu, el = int(up[jp]), int(lo[jp])
    for e, cc in ((eu, "#d62728"), (el, "#1f77b4")):
        axb.plot(abs(dI[e, xp])/amp, mmy(e), "s", ms=7, color=cc, mec="k",
                 mew=0.6, zorder=5)
    axb.annotate("", xy=(0.92, mmy(eu)), xytext=(0.92, mmy(el)),
                 arrowprops=dict(arrowstyle="<->", color="k", lw=1.2))
    axb.text(0.945, 0.5*(mmy(eu) + mmy(el)), r"$W$", fontsize=12, va="center")
    axb.set_xlim(0, 1.05)
    axb.set_ylim(mmy(y1c), mmy(y0c))
    axb.set_xlabel(r"$|\Delta\bar I|\,/\,|\Delta\bar I|_{99}$")
    axb.set_ylabel(r"$y\,\mathrm{[mm]}$")
    axb.text(0.012, 0.96, "(b)", transform=axb.transAxes, ha="left",
             va="top", fontsize=14, bbox=dict(fc="white", ec="none", alpha=0.85, pad=2))

    # (c) I' + sampling path + lambda markers
    axc = fig.add_subplot(gs[1, 1])
    cy0, cy1 = int(min(vys)) - 80, int(max(vys)) + 80
    cx0, cx1 = vx0 - 40, vx1 + 40
    sub_img = d[cy0:cy1, cx0:cx1]
    vv = np.percentile(np.abs(sub_img), 99)
    axc.imshow(sub_img, cmap="RdBu_r", vmin=-vv, vmax=vv,
               extent=[mmx(cx0), mmx(cx1), mmy(cy1), mmy(cy0)])
    axc.plot(mmx(vxs), mmy(vys), color="k", lw=1.1)
    mk = []
    for smk in s_marks:
        jj = int(smk/ds)
        if jj < len(vxs):
            mk.append((mmx(vxs[jj]), mmy(vys[jj])))
            axc.plot(*mk[-1], "o", ms=4.5, mfc="yellow", mec="k", mew=0.7)
    if len(mk) >= 3:
        (xa, ya), (xb2, yb2) = mk[1], mk[2]
        axc.annotate("", xy=(xa, ya + 2.5), xytext=(xb2, yb2 + 2.5),
                     arrowprops=dict(arrowstyle="<->", color="limegreen",
                                     lw=2.2))
        axc.text(0.5*(xa + xb2), ya + 4.9, rf"$\lambda={lam_mm:.1f}$ mm",
                 fontsize=11, ha="center",
                 bbox=dict(fc="white", ec="none", alpha=0.85, pad=2))
    axc.set_xlabel(r"$(x-x_b)\,\mathrm{[mm]}$")
    axc.set_ylabel(r"$y\,\mathrm{[mm]}$")
    axc.text(0.012, 0.96, "(c)", transform=axc.transAxes, ha="left",
             va="top", fontsize=14, bbox=dict(fc="white", ec="none", alpha=0.85, pad=2))

    fig.savefig(FIGDIR/"extraction_defs_1701.png", bbox_inches="tight")
    plt.close(fig)
    print(f"upper {ang_u:+.2f} lower {ang_l:+.2f}  W({X_PROFILE_MM:.0f}mm) = "
          f"{(lo[jp]-up[jp])*mmppx:.1f} mm  lambda = {lam_mm:.1f} mm "
          f"({lam_mm/ht:.2f} h_t)")
    print(f"[figure] {FIGDIR/'extraction_defs_1701.png'}")


if __name__ == "__main__":
    main()
