"""Record registry and vortex-spacing estimator.

Holds the settings of every record (session, image scale, geometry marks, flow window) and computes the
shear-layer vortex spacing: RMS-weighted sampling path, wavelength-adaptive detrend, frame-ensemble
autocorrelation, and a windowed spectral cross-check.

Reads the frame sequence of a record from FRAMES_ROOT and the fields and marks in its MVI_nnnn folder.
Writes strip_cfg.json and the B5 figures into that folder.

Usage: python final_runs.py [record numbers]
"""
import json
import sys
import numpy as np
from pathlib import Path
from PIL import Image
from scipy.ndimage import gaussian_filter1d, gaussian_filter
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

BASE = Path(__file__).parent
FRAMES_ROOT = BASE/"frames"

CASES = {
    #        folder      flow(f0,f1) ycorr-override  session
    "1640": ("MVI_1640", None,       None,           "B"),
    "1641": ("MVI_1641", None,       None,           "B"),
    "1643": ("MVI_1643", (32, 132),  None,           "B"),
    "1644": ("MVI_1644", None,       None,           "B"),
    "1647": ("MVI_1647", None,       None,           "B"),
    "1648": ("MVI_1648", None,       None,           "B"),
    "1699": ("MVI_1699", (52, 322),  (550, 640),     "C"),
    "1701": ("MVI_1701", (40, 595),  (470, 625),     "C"),
    "1704": ("MVI_1704", (30, 295),  (440, 520),     "C"),
    "1710": ("MVI_1710", (2703, 2921), None, "A"),
    "1712": ("MVI_1712", (1601, 1903), None, "A"),
    "1714": ("MVI_1714", (372, 714),   (475, 595), "A"),
    "1717": ("MVI_1717", (228, 503),   None, "A"),
    "1719": ("MVI_1719", (1143, 1428), None, "A"),
    "1722": ("MVI_1722", (132, 380),   None, "A"),
}
SESS = {"B": dict(mmppx=0.0440, ht=4.89), "C": dict(mmppx=0.0626, ht=4.00),
        "A": dict(mmppx=0.0350, ht=5.25)}
MMPPX_OVERRIDE = {"1710": 0.0400}
FLOW_SHIFT = {"1712": (9, 0), "1717": (-40, 0), "1719": (7, 0),
              "1722": (-16, 0)}
SETPT = {"1640": 65, "1641": 75, "1643": 100, "1644": 115, "1647": 150,
         "1648": 180, "1699": 140, "1701": 145, "1704": 135,
         "1710": 150, "1712": 105, "1714": 75, "1717": 145,
         "1719": 175, "1722": 60}
# run-average delivered mass flow, g/s, mdot_best from the tank-decay
# survey (isothermal/adiabatic midpoint); 1704 spans the stick portions.
MDOT = {"1640": 36.7, "1641": 29.8, "1643": 36.9, "1644": 43.0,
        "1647": 43.8, "1648": 26.2, "1699": 56.8, "1701": 51.9,
        "1704": 31.9, "1710": 68.3, "1712": 43.3, "1714": 29.1,
        "1717": 58.6, "1719": 62.2, "1722": 21.0}
SETPT_SOURCE = ("tank_decay_survey_202607_data.csv schlieren_video column "
                "(B: 0032-0040; C: 0150/0152/0163; A: 0816-0822"
                "). 1704 stick-free outlet reads ~95 psig.")
WOFF_SESS = {"B": (50, 470), "C": (50, 890), "A": (50, 890)}
WOFF_OVERRIDE = {"1704": (50, 700)}  # chain coherent to ~x_b+700; corridor tightened to the chain band
SD0_SESS = {"B": 40, "C": 40, "A": 100}
SDCAP_SESS = {"B": 120, "C": 120, "A": 200}
DEG_OVERRIDE = {}
                    # cross-path spread is quoted as uncertainty instead)
# C window longer: lambda ~150-170 px there, and the strip must span >= ~5
# lambda for the global autocorrelation (420 px = 2.5 lambda -> guard trips).

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["cmr10"], "font.size": 18,
    "mathtext.fontset": "cm", "axes.unicode_minus": False,
    "savefig.dpi": 300, "axes.linewidth": 0.8,
    "xtick.direction": "in", "ytick.direction": "in",
})

MODEL = {"A": "ARL", "B": "ARM", "C": "ARH"}


def run(name, deg_force=None, figs=True, save=True, frozen=False):
    sub, flow, ycorr_ov, sess = CASES[name]
    out = BASE/sub if sub else BASE
    S = SESS[sess]
    mmppx, ht = MMPPX_OVERRIDE.get(name, S["mmppx"]), S["ht"]

    marks = json.loads((out/"geometry_marks.json").read_text())
    fsx, fsy = FLOW_SHIFT.get(name, (0, 0))
    xb = marks["spike_base_x"] + fsx
    yb = 0.5*(marks["spike_base_top"][1] + marks["spike_base_bottom"][1]) + fsy

    files = sorted((FRAMES_ROOT/f"mvi{name}_frames").glob("f*.png"))
    mean_p = out/"mean_flowon.npy"
    mean = np.load(mean_p if mean_p.exists() else out/"mean.npy")
    rms = np.load(out/"rms.npy")
    if flow is None:
        energy = np.load(out/"energy.npy")
        on = np.where(energy > 0.3*np.percentile(energy, 95))[0]
        flow = (int(on.min())+8, int(on.max())-5)
    f0, f1 = flow

    WOFF = WOFF_OVERRIDE.get(name, WOFF_SESS[sess])
    x0, x1 = int(round(xb))+WOFF[0], int(round(xb))+WOFF[1]
    xs = np.arange(x0, x1)

    if ycorr_ov is not None:
        y0, y1 = ycorr_ov
    else:
        sm = gaussian_filter(rms, 3)
        yc = int(np.clip(yb, 260, rms.shape[0]-260))
        ridge = np.array([yc-260 + np.argmax(sm[yc-260:yc+260, x]) for x in xs])
        ymed = int(np.median(ridge))
        y0, y1 = ymed-60, ymed+60

    yy = np.arange(y0, y1)
    w = np.clip(rms[y0:y1, x0:x1] - np.percentile(rms[y0:y1, x0:x1], 60), 0, None)
    colw = w.sum(0)
    cent = (w*yy[:, None]).sum(0)/np.maximum(colw, 1e-9)
    valid = colw > np.percentile(colw, 40)
    deg = deg_force if deg_force is not None else DEG_OVERRIDE.get(name, 2)
    q = np.polyfit(xs[valid], cent[valid], deg, w=colw[valid])
    ys = np.clip(np.polyval(q, xs), 5, rms.shape[0]-6)
    hw, nn = 4, len(xs)
    ds = float(np.mean(np.hypot(1.0, np.gradient(ys))))
    ridge_path = np.array([y0 + np.argmax(rms[y0:y1, x]) for x in xs])
    rms_strip = np.mean([rms[int(round(ys[j])), xs[j]] for j in range(nn)])
    rms_ridge = np.mean([rms[ridge_path[j], xs[j]] for j in range(nn)])
    capture = float(rms_strip/rms_ridge)

    I = np.zeros((f1-f0, nn))
    for k, i in enumerate(range(f0, f1)):
        f = np.asarray(Image.open(files[i]), float) - mean
        for j in range(nn):
            ycn = int(round(ys[j]))
            I[k, j] = f[ycn-hw:ycn+hw+1, xs[j]].mean()
    def _autocorr_pick(sd):
        Idl = I - gaussian_filter1d(I, sd, axis=1)
        winl = np.hanning(nn)
        nfftl = 2**int(np.ceil(np.log2(2*nn)))
        Spl = np.abs(np.fft.rfft(Idl*winl, nfftl, axis=1))**2
        Rl = np.fft.irfft(Spl.mean(0), nfftl)[:nn//2]
        Rl /= Rl[0]
        lagsl = np.arange(nn//2)*ds
        Rsl = gaussian_filter1d(Rl, 4)
        zcl = np.where(Rsl < 0)[0]
        laml, flagl = np.nan, "NO-ZERO-CROSS"
        if len(zcl):
            j0l = zcl[0]
            jl = j0l + int(np.argmax(Rsl[j0l:]))
            if Rsl[jl] > 0.02 and jl < 0.95*len(Rsl):
                laml, flagl = lagsl[jl], "OK"
            else:
                flagl = "WEAK"
        return Idl, Rl, lagsl, laml, flagl

    sd0, sd_cap = SD0_SESS[sess], SDCAP_SESS[sess]
    Id, R, lags, lam, flag = _autocorr_pick(sd0)
    sigma_d = sd0
    lam_pass1 = lam
    for _ in range(3):
        if not np.isfinite(lam):
            break
        sd_new = int(np.clip(0.5*lam/max(ds, 1e-9), 40, sd_cap))
        if sd_new == sigma_d:
            break
        Id2, R2, lags2, lam2, flag2 = _autocorr_pick(sd_new)
        if not np.isfinite(lam2):      # refuse regression to WEAK
            break
        conv = abs(lam2 - lam)/lam < 0.02
        Id, R, lags, lam, flag, sigma_d = Id2, R2, lags2, lam2, flag2, sd_new
        if conv:
            break
    W = {"B": 300, "C": 400, "A": 600}[sess]   # corrected-lambda scale:
    # 200-px windows are < lambda for B; 300 px gives ONE cross-check
    # window (no profile). A: lambda ~ 260-380 px -> 600 px window and a
    # 1/500 band floor (the 1/300 floor cannot report lambda > 300 px).
    band_lo = 1/500 if sess == "A" else 1/300
    lam_w = []
    for a in range(0, nn-W+1, W//2):
        seg = Id[:, a:a+W]*np.hanning(W)
        Pm = (np.abs(np.fft.rfft(seg, 2048, axis=1))**2).mean(0)
        fr = np.fft.rfftfreq(2048, d=1.0)
        bm = (fr > band_lo) & (fr < 1/8)
        lam_w.append(1/fr[bm][np.argmax(Pm[bm])])
    if frozen and (out/"strip_cfg.json").exists():
        prev = json.loads((out/"strip_cfg.json").read_text())
        lam_rerun = lam
        lam_frozen = prev.get("lam_px")
        if lam_frozen is None:
            lam = np.nan
        else:
            lam = float(lam_frozen)
        flag = prev.get("flag", flag)
        fs = "none" if lam_frozen is None else f"{lam_frozen:.1f}px"
        rs = f"{lam_rerun:.1f}px" if np.isfinite(lam_rerun) else "none"
        print(f"MVI_{name} [frozen] lambda {fs} (rerun {rs})")

    Rhalf = float(R[int(lags.searchsorted(lam/2))]) if np.isfinite(lam) else None
    lam_ht = lam*mmppx/ht if np.isfinite(lam) else None

    cfg = dict(video=f"MVI_{name}", session=sess, spike_base_x=xb,
               window_x=[x0, x1], window_rel_base=list(WOFF),
               y_corridor=[int(y0), int(y1)],
               quad_coeffs=[float(v) for v in q], flow_frames=[f0, f1],
               lam_px=None if not np.isfinite(lam) else round(float(lam), 1),
               flag=flag, lam_over_ht=None if lam_ht is None else round(lam_ht, 3),
               lam_windowed_px=[round(float(v), 1) for v in lam_w],
               R_at_half_lam=None if Rhalf is None else round(Rhalf, 3),
               strip_deg=deg, ridge_capture=round(capture, 3),
               sigma_d=sigma_d, sigma_d0=sd0,
               lam_pass1_px=None if not np.isfinite(lam_pass1) else round(float(lam_pass1), 1),
               P_set_psig=SETPT[name], P_set_source=SETPT_SOURCE,
               mdot_best_gps=MDOT.get(name),
               flow_shift_px=list(FLOW_SHIFT.get(name, (0, 0))),
               mmppx=mmppx, h_t_mm=ht,
               geometry="manual marks with flow-epoch shift")
    if save:
        (out/"strip_cfg.json").write_text(json.dumps(cfg, indent=2))
    if not figs:
        print(f"MVI_{name} deg={deg}: lambda={lam if np.isfinite(lam) else float('nan'):6.1f}px "
              f"[{flag}] R(l/2)={Rhalf if Rhalf else float('nan'):+.2f} "
              f"capture={capture:.3f} win={[int(v) for v in lam_w]}")
        return cfg

    tag = f"{MODEL[sess]}-{SETPT[name]}"
    mmx = lambda p: (p - xb)*mmppx          # x px -> mm from spike base
    mmy = lambda p: (yb - p)*mmppx          # y px -> mm above base centerline

    # ── B5a: best detrended frame + strip + lambda markers ──
    best_k = int(np.argmax(Id.std(axis=1)))
    best_i = best_k + f0
    f = np.asarray(Image.open(files[best_i]), float) - mean
    d = gaussian_filter(f - gaussian_filter1d(f, 40, axis=1), 2)
    vx0, vx1 = x0-60, x1+60
    vy0, vy1 = y0-80, y1+80
    subimg = d[vy0:vy1, vx0:vx1]
    v = np.percentile(np.abs(subimg), 99)
    fig, ax = plt.subplots(figsize=(9.8, 4.6))
    ax.imshow(subimg, cmap="RdBu_r", vmin=-v, vmax=v,
              extent=[mmx(vx0), mmx(vx1), mmy(vy1), mmy(vy0)])
    ax.plot(mmx(xs), mmy(ys), color="k", lw=1.1)
    if np.isfinite(lam):
        for smk in np.arange(0, nn*ds, lam):
            jj = int(smk/ds)
            if jj < nn:
                ax.plot(mmx(xs[jj]), mmy(ys[jj]), "o", ms=4.5,
                        mfc="yellow", mec="k", mew=0.7)
    ax.set_xlabel(r"$(x-x_b)\,\mathrm{[mm]}$")
    ax.set_ylabel(r"$y\,\mathrm{[mm]}$")
    ax.text(0.015, 0.965, tag, transform=ax.transAxes,
            ha="left", va="top", fontsize=15,
            bbox=dict(fc="white", ec="none", alpha=0.85, pad=2))
    fig.savefig(out/"B5a_frame_strip.png", bbox_inches="tight")
    plt.close(fig)

    # ── B5b: I'(s) + <R>(Ds) ──
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(8.6, 5.8))
    s_mm = np.arange(nn)*ds*mmppx
    a1.plot(s_mm, Id[best_k], lw=0.9, color="#333333")
    if np.isfinite(lam):
        for smk in np.arange(0, nn*ds, lam):
            a1.axvline(smk*mmppx, color="#d62728", lw=0.6, alpha=0.45)
    a1.set_xlim(0, s_mm[-1])
    a1.set_xlabel(r"$s\,\mathrm{[mm]}$")
    a1.set_ylabel(r"$I'(s)$")
    a1.text(0.985, 0.94, tag, transform=a1.transAxes, ha="right",
            va="top", fontsize=15,
            bbox=dict(fc="white", ec="none", alpha=0.85, pad=2))
    a2.plot(lags*mmppx, R, lw=1.2, color="#1a1a1a")
    a2.axhline(0, color="k", lw=0.5)
    if np.isfinite(lam):
        a2.axvline(lam*mmppx, color="#d62728", ls="--", lw=1.1,
                   label=rf"$\lambda$ = {lam*mmppx:.1f} mm")
        a2.axvline(lam*mmppx/2, color="#1f77b4", ls=":", lw=1.1,
                   label=r"$\lambda/2$")
        a2.legend(frameon=False)
    else:
        a2.text(0.97, 0.9,
                "no reliable global rebound;\nreported windowed-only",
                transform=a2.transAxes, ha="right", va="top", fontsize=9)
    a2.set_xlabel(r"$\Delta s\,\mathrm{[mm]}$")
    a2.set_ylabel(rf"$\langle R \rangle_{{N_f={f1-f0}}}$")
    fig.tight_layout()
    fig.savefig(out/"B5b_signal_autocorr.png", bbox_inches="tight")
    plt.close(fig)

    # ── B5c: context ──
    fig, ax = plt.subplots(figsize=(9.8, 5.6))
    v0m, v1m = np.percentile(mean, (2, 99.5))
    ax.imshow(mean, cmap="gray", vmin=v0m, vmax=v1m,
              extent=[mmx(0), mmx(mean.shape[1]), mmy(mean.shape[0]), mmy(0)])
    ax.add_patch(Rectangle((mmx(vx0), mmy(vy1)), (vx1-vx0)*mmppx,
                           (vy1-vy0)*mmppx, fill=False, edgecolor="red", lw=1.4))
    ax.plot(mmx(xs), mmy(ys), color="red", lw=0.9, ls="--")
    ax.plot([0], [0], marker="v", ms=8, color="limegreen", mec="k",
            label=r"spike base ($x_b$)")
    ax.set_xlabel(r"$(x-x_b)\,\mathrm{[mm]}$")
    ax.set_ylabel(r"$y\,\mathrm{[mm]}$")
    ax.text(0.015, 0.97, tag, transform=ax.transAxes, ha="left", va="top",
            fontsize=15, color="white",
            bbox=dict(fc="black", ec="none", alpha=0.55, pad=2))
    leg = ax.legend(loc="upper right", frameon=False)
    for t in leg.get_texts():
        t.set_color("white")
    fig.savefig(out/"B5c_context.png", bbox_inches="tight")
    plt.close(fig)

    lam_s = f"{lam:6.1f}" if np.isfinite(lam) else "   nan"
    lh = f"{lam_ht:4.2f}" if lam_ht else " -- "
    print(f"MVI_{name} [{sess}] base={xb:6.1f} win={x0}-{x1} y={y0}-{y1} "
          f"N_f={f1-f0:3d}  lambda={lam_s}px [{flag}]  lam/h_t={lh}  "
          f"R(l/2)={Rhalf if Rhalf else float('nan'):+.2f}  "
          f"win_lam={[int(v) for v in lam_w]}")


if __name__ == "__main__":
    names = sys.argv[1:] if len(sys.argv) > 1 else list(CASES)
    for n in names:
        run(n)
