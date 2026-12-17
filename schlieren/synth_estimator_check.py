"""Synthetic validation of the vortex-spacing estimator on sequences with a prescribed wavelength.
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d

rng = np.random.default_rng(7)


def make_frames(nn, lam, nf, amp=1.0, noise=1.5, ln=25, wjit=0.10):
    I = np.zeros((nf, nn))
    x = np.arange(nn)
    for k in range(nf):
        lam_k = lam*(1 + wjit*rng.standard_normal())
        phase = rng.uniform(0, 2*np.pi)
        sig = amp*np.sin(2*np.pi*x/lam_k + phase)
        bb = gaussian_filter1d(rng.standard_normal(nn), ln)
        bb *= noise*amp/np.maximum(bb.std(), 1e-9)
        I[k] = sig + bb + 0.3*amp*rng.standard_normal(nn)
    return I


def estimators(I):
    nn = I.shape[1]
    Id = I - gaussian_filter1d(I, 40, axis=1)
    win = np.hanning(nn)
    nfft = 2**int(np.ceil(np.log2(2*nn)))
    S = np.abs(np.fft.rfft(Id*win, nfft, axis=1))**2
    R = np.fft.irfft(S.mean(0), nfft)[:nn//2]
    R /= R[0]
    Rs = gaussian_filter1d(R, 4)
    zc = np.where(Rs < 0)[0]
    if not len(zc):
        return np.nan, np.nan, np.nan
    j0 = zc[0]
    jpk = j0 + int(np.argmax(Rs[j0:]))
    lamA = float(jpk) if (Rs[jpk] > 0.02 and jpk < 0.95*len(Rs)) else np.nan
    jmin = int(np.argmin(Rs))
    lamB = 2.0*jmin
    W = 200 if nn <= 500 else 400
    lams = []
    for a in range(0, nn-W+1, W//2):
        seg = Id[:, a:a+W]*np.hanning(W)
        Pm = (np.abs(np.fft.rfft(seg, 2048, axis=1))**2).mean(0)
        fr = np.fft.rfftfreq(2048, d=1.0)
        bm = (fr > 1/300) & (fr < 1/8)
        lams.append(1/fr[bm][np.argmax(Pm[bm])])
    return lamA, lamB, float(np.mean(lams))


for tag, nn, lam, nf in (("B-like", 420, 140.0, 150), ("C-like", 840, 200.0, 300)):
    A, B, C = [], [], []
    for _ in range(25):
        a, b, c = estimators(make_frames(nn, lam, nf))
        if np.isfinite(a):
            A.append(a)
        B.append(b)
        C.append(c)
    A, B, C = map(np.array, (A, B, C))
    print(f"{tag} (lambda_true = {lam:.0f} px, strip {nn}, N_f {nf}, noise 1.5x, "
          f"wavelength jitter 10%):")
    print(f"  A rebound peak : {A.mean():6.1f} +/- {A.std():4.1f}  "
          f"(bias {100*(A.mean()-lam)/lam:+5.1f}%)  [n={len(A)}/25 detected]")
    print(f"  B 2x lobe min  : {B.mean():6.1f} +/- {B.std():4.1f}  "
          f"(bias {100*(B.mean()-lam)/lam:+5.1f}%)")
    print(f"  C windowed mode: {C.mean():6.1f} +/- {C.std():4.1f}  "
          f"(bias {100*(C.mean()-lam)/lam:+5.1f}%)")
