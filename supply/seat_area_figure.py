"""Effective regulator seat area from every run of the tank-decay survey, against the seat area
that the design mass flow requires (choked flow through the nozzle throat of each model).
"""

import csv
import io
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS_CSV = os.path.join(HERE, "tank_decay_survey_202607_results.csv")

# Required seat area is a function of cylinder pressure:
#   A_req(P_tank) = (P0_chamber / P_tank) * A*_throat        [eq:meth-Areq]
REQ_LO = (60.0, 635.36)    # Spike C at 60 psia (weakest requirement)
REQ_HI = (120.0, 864.5)    # Spike A at 120 psia (worst case)

C_STEADY = "#2a78d6"
C_FALL = "#e34948"     # red/orange triangles
C_SURFACE = "#ffffff"

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "axes.edgecolor": "black", "axes.labelcolor": "black",
    "xtick.color": "black", "ytick.color": "black",
    "text.color": "black", "font.size": 11, "font.family": "serif",
    "font.serif": ["cmr10"], "mathtext.fontset": "cm", "axes.unicode_minus": False,
    "axes.labelsize": 11, "xtick.labelsize": 10, "ytick.labelsize": 10,
    "axes.grid": False,
    "axes.spines.top": False, "axes.spines.right": False,
})


def load():
    rows = []
    with open(RESULTS_CSV, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["rise_based"] != "True":
                continue
            rows.append(dict(
                video=r["sensor_video"],
                p_tank=float(r["p_tank_mean_psia"]),
                a_eff=float(r["A_seat_eff_mm2"]),
                mdot=float(r["mdot_best"]),
                nonlinear=r["nonlinear"].lower().startswith("yes"),
            ))
    return rows


def main():
    rows = load()
    EXCLUDE = {"9100"}
    rows = [r for r in rows if r["video"] not in EXCLUDE]
    pt = np.array([r["p_tank"] for r in rows])
    ae = np.array([r["a_eff"] for r in rows])
    md = np.array([r["mdot"] for r in rows])
    steady = np.array([not r["nonlinear"] for r in rows])

    # Power-law fit (log-space least squares -- relative-error weighting,
    # appropriate for gauge-percentage reading error; the linear-axis NLS
    # alternative gives b = -0.85, noted in the thesis text).
    b_exp, log_a = np.polyfit(np.log(pt), np.log(ae), 1)
    a_coef = np.exp(log_a)
    pred = a_coef * pt ** b_exp
    res = ae - pred
    rms = np.sqrt((res ** 2).mean())
    r2_log = 1 - np.sum((np.log(ae) - np.log(pred)) ** 2) / \
        np.sum((np.log(ae) - np.log(ae).mean()) ** 2)
    r2_lin = 1 - np.sum(res ** 2) / np.sum((ae - ae.mean()) ** 2)
    rel = res / pred
    from scipy import stats as _st
    n = len(pt)
    lx, ly = np.log(pt), np.log(ae)
    res = _st.linregress(lx, ly)
    tcrit = _st.t.ppf(0.975, n - 2)
    ci = (res.slope - tcrit * res.stderr, res.slope + tcrit * res.stderr)
    # unweighted fit on linear axes (nonlinear least squares on A = a P^b)
    from scipy.optimize import curve_fit
    (a_u, b_u), _ = curve_fit(lambda P, a, b: a * P ** b, pt, ae,
                              p0=(a_coef, b_exp), maxfev=20000)
    # direct power-law fit of delivered flow vs tank pressure
    resm = _st.linregress(np.log(pt), np.log(md))
    cim = (resm.slope - tcrit * resm.stderr, resm.slope + tcrit * resm.stderr)
    print(f"n runs in fit: {n}")
    print(f"survey seat area: mean {ae.mean():.1f} +/- {ae.std(ddof=1):.1f} mm^2")
    print(f"log-space exponent: {res.slope:.2f} (95% CI {ci[0]:.2f} to {ci[1]:.2f})")
    print(f"unweighted linear-axis exponent: {b_u:.2f}")
    print(f"direct mdot fit: mdot ~ P_tank^{resm.slope:.2f} "
          f"(95% CI {cim[0]:.2f} to {cim[1]:.2f})")
    print(f"fit: A_T^R = {a_coef:.0f} P_tank^{b_exp:.2f} mm^2 "
          f"(log R^2 {r2_log:.2f}, linear-axis R^2 {r2_lin:.2f})")
    print(f"linear-axis scatter about fit: RMS {rms:.2f} mm^2; "
          f"relative RMS steady {np.sqrt((rel[steady]**2).mean())*100:.0f}% / "
          f"falling {np.sqrt((rel[~steady]**2).mean())*100:.0f}%")

    fig, (axa, axb) = plt.subplots(1, 2, figsize=(6.9, 3.7))
    P = np.linspace(250, 2000, 300)
    fit = a_coef * P ** b_exp

    # ---- (a) linear axes: the data as measured -------------------------
    axa.plot(P, fit, "-", lw=1.8, color="black", zorder=3)
    axa.plot(pt[steady], ae[steady], "o", ms=7, color=C_STEADY,
             markeredgecolor=C_SURFACE, markeredgewidth=0.9,
             linestyle="none", zorder=4)
    axa.plot(pt[~steady], ae[~steady], "^", ms=7, color=C_FALL,
             markeredgecolor=C_SURFACE, markeredgewidth=0.9,
             linestyle="none", zorder=4)
    axa.set_xlim(0, 2000)
    axa.set_ylim(0, 12)
    axa.xaxis.set_major_locator(plt.MultipleLocator(500))
    axa.yaxis.set_major_locator(plt.MultipleLocator(2))
    axa.set_xlabel(r"$P_{\mathrm{tank}}$ (psia)")
    axa.set_ylabel(r"$A_{r,\mathrm{eff}}$ (mm$^2$)")
    axa.text(0.03, 0.97, "(a)", transform=axa.transAxes,
             fontsize=11, va="top")

    # ---- (b) log axes: fit vs the choked-operation requirement --------
    req_lo = REQ_LO[0] / P * REQ_LO[1]
    req_hi = REQ_HI[0] / P * REQ_HI[1]
    axb.fill_between(P, req_lo, req_hi, color="#e3e3e3", zorder=1)
    axb.plot(P, req_lo, ls=":", lw=1.3, color="black", zorder=2)
    axb.plot(P, req_hi, ls=":", lw=1.3, color="black", zorder=2)
    axb.plot(P, fit, "-", lw=1.8, color="black", zorder=3)
    axb.plot(pt[steady], ae[steady], "o", ms=7, color=C_STEADY,
             markeredgecolor=C_SURFACE, markeredgewidth=0.9,
             linestyle="none", zorder=4)
    axb.plot(pt[~steady], ae[~steady], "^", ms=7, color=C_FALL,
             markeredgecolor=C_SURFACE, markeredgewidth=0.9,
             linestyle="none", zorder=4)

    gaps = (REQ_LO[0] / pt * REQ_LO[1]) / ae
    i_min = int(np.argmin(gaps))
    axb.text(1950, np.interp(1500, P, req_hi), "required",
             fontsize=10, ha="right", va="bottom")
    print(f"gap: min {gaps.min():.1f}x (run {rows[i_min]['video']}), "
          f"median {np.median(gaps):.1f}x")

    axb.set_yscale("log")
    axb.set_xlim(0, 2000)
    axb.set_ylim(1, 400)
    axb.set_yticks([1, 10, 100])
    axb.set_yticklabels(["1", "10", "100"])
    axb.xaxis.set_major_locator(plt.MultipleLocator(500))
    axb.set_xlabel(r"$P_{\mathrm{tank}}$ (psia)")
    axb.text(0.03, 0.97, "(b)", transform=axb.transAxes,
             fontsize=11, va="top")

    # Shared legend above both panels, clear of all data.
    handles = [
        plt.Line2D([], [], marker="o", color=C_STEADY, linestyle="none",
                   ms=7, markeredgecolor=C_SURFACE, label="steady outlet"),
        plt.Line2D([], [], marker="^", color=C_FALL, linestyle="none",
                   ms=7, markeredgecolor=C_SURFACE, label="falling outlet"),
        plt.Line2D([], [], color="black", lw=1.8,
                   label=f"fit $A_{{r,\\mathrm{{eff}}}} \\propto P_{{\\mathrm{{tank}}}}^{{{b_exp:.2f}}}$"),
        plt.Line2D([], [], color="black", lw=1.3, ls=":",
                   label=r"required for choking, $\propto P_{\mathrm{tank}}^{-1}$"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False,
               fontsize=9.5, columnspacing=1.0, handletextpad=0.4,
               bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    path = os.path.join(HERE, "regulator_seat_area_vs_tank_pressure.png")
    fig.savefig(path, dpi=200)
    print(f"[figure] {path}")
    plt.close(fig)


if __name__ == "__main__":
    main()
