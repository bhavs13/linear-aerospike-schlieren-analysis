"""Audio-track reduction: envelope-based run timing and Welch spectra of the flow-on and pre-flow intervals.
"""
import subprocess
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy import signal
from scipy.ndimage import median_filter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = Path(__file__).parent
RAW = BASE / "raw_video"        # camera files MVI_nnnn.mov (not in this repository)
CACHE = BASE / "audio_cache"    # extracted audio tracks, written here
FIGDIR = BASE / "figures"
FIGDIR.mkdir(exist_ok=True)
# audio extract of an early test (not in this repository)
EARLY = RAW / "Test2_ScreechAudio.mp3"

BAND = {"1701": (2060., 2710.), "1647": (3910., 4780.)}

plt.rcParams.update({
    # 15pt: prints ~10pt at 0.95\linewidth for a 9.2in canvas
    "font.family": "serif", "font.size": 15, "mathtext.fontset": "dejavuserif",
    "savefig.dpi": 300, "axes.linewidth": 0.8,
    "xtick.direction": "in", "ytick.direction": "in",
})


def panel_mark(ax, s):
    ax.text(0.012, 0.96, s, transform=ax.transAxes, ha="left", va="top",
            fontsize=15, bbox=dict(fc="white", ec="none", alpha=0.85, pad=2))


def load(name):
    CACHE.mkdir(parents=True, exist_ok=True)
    wav = CACHE / f"mvi{name}.wav"
    if not wav.exists():
        subprocess.run(["ffmpeg", "-y", "-v", "error",
                        "-i", str(RAW / f"MVI_{name}.mov"),
                        "-vn", "-ac", "1", "-acodec", "pcm_s16le", str(wav)],
                       check=True)
    fs, x = wavfile.read(wav)
    return fs, x.astype(float) / 32768.0


def flow_window(x, fs):
    win = int(0.05 * fs)
    rms = np.sqrt(np.convolve(x**2, np.ones(win)/win, mode="same"))
    on = rms > 0.5 * np.percentile(rms, 95)
    i0, i1 = int(np.argmax(on)), int(len(on) - np.argmax(on[::-1]) - 1)
    return i0, i1


def tones(seg, fs, fmin=300., fmax=12000., min_db=6.):
    f, P = signal.welch(seg, fs, nperseg=8192)
    Pdb = 10*np.log10(P + 1e-20)
    cont = median_filter(Pdb, size=101)
    exc = Pdb - cont
    band = (f > fmin) & (f < fmax)
    pk, _ = signal.find_peaks(np.where(band, exc, 0), height=min_db,
                              distance=20)
    return f, Pdb, cont, sorted(zip(f[pk], exc[pk]), key=lambda z: -z[1])


def main():
    # ── tone tables for both featured records ──
    for name in ("1701", "1647"):
        fs, x = load(name)
        i0, i1 = flow_window(x, fs)
        _, _, _, tt = tones(x[i0:i1], fs)
        print(f"MVI_{name}: flow {i0/fs:.1f}-{i1/fs:.1f}s; tones "
              + "  ".join(f"{fq:.0f}Hz(+{e:.0f}dB)" for fq, e in tt[:6]))

    # ── figure: MVI_1701 ──
    name = "1701"
    fs, x = load(name)
    i0, i1 = flow_window(x, fs)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9.2, 7.6),
                                 gridspec_kw={"height_ratios": [1.0, 1.0]})

    ff, ts, S = signal.spectrogram(x, fs, nperseg=4096, noverlap=3072)
    Sdb = 10*np.log10(S + 1e-20)
    v1 = Sdb.max()
    pm = a1.pcolormesh(ts, ff/1e3, Sdb, vmin=v1 - 65, vmax=v1,
                       cmap="magma", shading="auto", rasterized=True)
    a1.axvline(i0/fs, color="w", lw=1.0, ls=":")
    a1.axvline(i1/fs, color="w", lw=1.0, ls=":")
    a1.set_ylim(0, 12)
    a1.set_xlabel(r"$t\,\mathrm{[s]}$")
    a1.set_ylabel(r"$f\,\mathrm{[kHz]}$")
    panel_mark(a1, "(a)")
    cb = fig.colorbar(pm, ax=a1, fraction=0.03, shrink=0.72, label="PSD [dB]")
    cb.locator = plt.MaxNLocator(4)
    cb.update_ticks()

    f_on, P_on, cont, tt = tones(x[i0:i1], fs)
    pre = x[:max(i0 - int(0.2*fs), int(1.0*fs))]
    f_off, P_off = signal.welch(pre, fs, nperseg=8192)
    P_off = 10*np.log10(P_off + 1e-20)
    lo, hi = BAND[name]
    a2.axvspan(lo/1e3, hi/1e3, color="#cfe3f7", zorder=0,
               label=r"$U_c/\lambda$ band")
    a2.plot(f_on/1e3, P_on, lw=1.0, color="#1a1a1a", label="flow on")
    a2.plot(f_off/1e3, P_off, lw=1.0, color="#999999", label="pre-flow")
    for fq, e in tt[:4]:
        a2.plot(fq/1e3, np.interp(fq, f_on, P_on) + 1.5, marker="v",
                ms=6, color="#d62728", linestyle="none")
    a2.set_xlim(0.2, 12)
    a2.set_ylim(-97, -44)
    a2.set_xlabel(r"$f\,\mathrm{[kHz]}$")
    a2.set_ylabel(r"PSD [dB]")
    panel_mark(a2, "(b)")
    a2.legend(fontsize=12, loc="upper right", framealpha=0.95)
    fig.tight_layout()
    fig.savefig(FIGDIR / "audio_spectrum_1701.png", bbox_inches="tight")
    plt.close(fig)
    print(f"[figure] {FIGDIR / 'audio_spectrum_1701.png'}")

    # ── figure: early-campaign record (the screech-hypothesis origin) ──
    wav = CACHE / "early_test2.wav"
    if not wav.exists():
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(EARLY),
                        "-ac", "1", "-acodec", "pcm_s16le", str(wav)],
                       check=True)
    fs, x = wavfile.read(wav)
    x = x.astype(float) / 32768.0
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9.2, 7.6),
                                 gridspec_kw={"height_ratios": [1.0, 1.0]})
    ff, ts, S = signal.spectrogram(x, fs, nperseg=4096, noverlap=3072)
    Sdb = 10*np.log10(S + 1e-20)
    v1 = Sdb.max()
    pm = a1.pcolormesh(ts, ff/1e3, Sdb, vmin=v1 - 65, vmax=v1,
                       cmap="magma", shading="auto", rasterized=True)
    a1.set_ylim(0, 12)
    a1.set_xlabel(r"$t\,\mathrm{[s]}$")
    a1.set_ylabel(r"$f\,\mathrm{[kHz]}$")
    panel_mark(a1, "(a)")
    cb = fig.colorbar(pm, ax=a1, fraction=0.03, shrink=0.72, label="PSD [dB]")
    cb.locator = plt.MaxNLocator(4)
    cb.update_ticks()

    f_e, P_e, cont_e, tt_e = tones(x, fs, fmax=16000., min_db=10.)
    f0 = tt_e[0][0] if tt_e else np.nan
    a2.plot(f_e/1e3, P_e, lw=1.0, color="#1a1a1a")
    for k in (1, 2, 3):
        a2.axvline(k*f0/1e3, color="#d62728", ls="--", lw=1.0,
                   label=rf"$f_0 = {f0/1e3:.2f}$ kHz and harmonics"
                   if k == 1 else None)
    a2.set_xlim(0.2, 12)
    disp = (f_e >= 200) & (f_e <= 12000)
    a2.set_ylim(np.nanpercentile(P_e[disp], 2) - 4, np.nanmax(P_e[disp]) + 4)
    a2.set_xlabel(r"$f\,\mathrm{[kHz]}$")
    a2.set_ylabel(r"PSD [dB]")
    panel_mark(a2, "(b)")
    a2.legend(fontsize=12, loc="upper right", framealpha=0.95)
    fig.tight_layout()
    fig.savefig(FIGDIR / "audio_spectrum_early.png", bbox_inches="tight")
    plt.close(fig)
    print(f"early record tones: "
          + "  ".join(f"{fq:.0f}Hz(+{e:.0f}dB)" for fq, e in tt_e[:6]))
    print(f"[figure] {FIGDIR / 'audio_spectrum_early.png'}")


if __name__ == "__main__":
    main()
