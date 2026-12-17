"""Tank-decay survey reduction.

Mass balance on the cylinder for each run, between the gauge reading before the run and the reading just
after the valve closes. The isothermal and adiabatic limits bracket the unmeasured cylinder temperature;
the best estimate is their mean.

Reads tank_decay_survey_202607_data.csv. Writes tank_decay_survey_202607_results.csv and two figures.

Usage: python tank_decay_survey_202607.py
"""

import csv
import io
import math
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_CSV = os.path.join(HERE, "tank_decay_survey_202607_data.csv")
RESULTS_CSV = os.path.join(HERE, "tank_decay_survey_202607_results.csv")

GAMMA = 1.4
R_SPECIFIC = 296.78         # J/(kg K), N2
T0 = 300.0                  # K
SG = 0.967
RHO_STD = 1.158             # kg/m^3
PSI_TO_PA = 6894.76
P_AMB_PSI = 14.696
V_CYL_L = 11.0              # cylinder water capacity (L)

K_CHOKE = (math.sqrt(GAMMA / (R_SPECIFIC * T0))
           * (2.0 / (GAMMA + 1.0)) ** ((GAMMA + 1.0) / (2.0 * (GAMMA - 1.0))))
K_N2 = 816.0 / math.sqrt(SG * 540.0)   # scfh per (psia * Cv)

PRIOR_MDOT_BEST = {"8977": 37.2, "8971": 44.0, "8976": 49.3, "8970": 57.3,
                   "5833": 54.8, "0035": 38.8, "0036": 37.0}

C_SURFACE = "#fcfcfb"
C_SERIES1 = "#2a78d6"   # blue: primary series
C_SERIES6 = "#e34948"   # red: nonlinear-flagged runs
C_GRID = "#e1e0d9"
C_AXIS = "#c3c2b7"
C_INK = "#0b0b0b"
C_INK2 = "#52514e"
C_MUTED = "#898781"


def tank_decay_mdot(P_i_psia, P_f_psia, dt_s):
    """Isothermal / adiabatic / best mass flow (kg/s) from a blowdown."""
    V = V_CYL_L * 1e-3
    Pi, Pf = P_i_psia * PSI_TO_PA, P_f_psia * PSI_TO_PA
    m_i = Pi * V / (R_SPECIFIC * T0)
    m_f = Pf * V / (R_SPECIFIC * T0)
    mdot_iso = (m_i - m_f) / dt_s
    mdot_adi = m_i * (1.0 - (Pf / Pi) ** (1.0 / GAMMA)) / dt_s
    return mdot_iso, mdot_adi, 0.5 * (mdot_iso + mdot_adi)


def kg_s_to_scfh(mdot):
    return mdot / RHO_STD * 3600.0 / 0.02832


def load_runs():
    runs = []
    with open(DATA_CSV, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            r = dict(row)
            for k in ("set_pout_psig", "dial_lo_psig", "dial_hi_psig",
                      "dial_max_pm_psi", "start_p0_psig", "drop_p0_psig",
                      "end_p0_psig", "rise_p0_psig", "duration_s",
                      "rise_pout_psig"):
                r[k] = float(row[k]) if row[k].strip() else None
            runs.append(r)
    return runs


def reduce_run(r):
    """All derived quantities for one run. Pressures converted to absolute."""
    start_abs = r["start_p0_psig"] + P_AMB_PSI
    end_abs = r["end_p0_psig"] + P_AMB_PSI
    rise_abs = (r["rise_p0_psig"] + P_AMB_PSI) if r["rise_p0_psig"] is not None else None

    rise_based = rise_abs is not None
    Pf_abs = rise_abs if rise_based else end_abs
    mdot_iso, mdot_adi, mdot_best = tank_decay_mdot(start_abs, Pf_abs, r["duration_s"])
    # End-based isothermal value for the thermal-bias comparison
    mdot_iso_end = tank_decay_mdot(start_abs, end_abs, r["duration_s"])[0]

    dial_mid_psig = 0.5 * (r["dial_lo_psig"] + r["dial_hi_psig"])
    dial_mid_abs = dial_mid_psig + P_AMB_PSI
    cv_eff = kg_s_to_scfh(mdot_best) / (K_N2 * dial_mid_abs)
    droop = r["set_pout_psig"] - dial_mid_psig
    lockup = (r["rise_pout_psig"] - r["set_pout_psig"]
              if r["rise_pout_psig"] is not None else None)

    p_tank_mean_abs = 0.5 * (start_abs + Pf_abs)              # psia
    A_seat_eff_mm2 = mdot_best / (K_CHOKE * p_tank_mean_abs * PSI_TO_PA) * 1e6

    return dict(
        r,
        rise_based=rise_based,
        mdot_iso=mdot_iso * 1e3, mdot_adi=mdot_adi * 1e3, mdot_best=mdot_best * 1e3,
        mdot_iso_end=mdot_iso_end * 1e3,
        dial_mid_psig=dial_mid_psig, cv_eff=cv_eff, droop_psi=droop,
        lockup_psi=lockup, p_tank_mean_psia=p_tank_mean_abs,
        start_psia=start_abs, A_seat_eff_mm2=A_seat_eff_mm2,
    )


def banner(msg):
    print("\n" + "=" * 78 + "\n" + msg + "\n" + "=" * 78)


def stats(x):
    x = np.asarray(x, dtype=float)
    return x.mean(), x.std(ddof=1), np.median(x), x.min(), x.max()


def fmt_stats(label, x, unit=""):
    m, s, med, lo, hi = stats(x)
    print(f"  {label:<38} mean {m:7.1f} +/- {s:5.1f}   median {med:6.1f}   "
          f"range {lo:.1f}-{hi:.1f} {unit}")


def main():
    runs = [reduce_run(r) for r in load_runs()]
    primary = [r for r in runs if r["rise_based"]]     # rise-equilibrated mass balance
    flagged = [r for r in runs if not r["rise_based"]]

    banner(f"Tank-decay survey 2026-07: {len(runs)} runs "
           f"({len(primary)} rise-based, {len(flagged)} end-based only)")
    print("Mass balance: Start P0 -> Rise P0 (post-closure lockup reading), V = 11 L,")
    print("N2, T0 = 300 K. Gas may still be cold at the Rise reading -> iso = upper bound.")
    print("End-based runs (no recorded rise) are excluded from statistics and fits.")

    # ------------------------------------------------------------------
    # Per-run table
    # ------------------------------------------------------------------
    banner("Per-run reduction")
    print(f"{'schlieren':>9} {'sensor':>7} {'set':>5} {'tank(start->fin)':>17} "
          f"{'dt(s)':>6} {'m_iso':>7} {'m_adi':>7} {'m_best':>7} "
          f"{'Cv':>5} {'droop':>6} {'lockup':>7} {'A_eff':>6} {'NL':>10}")
    for r in runs:
        fin = r["rise_p0_psig"] if r["rise_based"] else r["end_p0_psig"]
        tag = "" if r["rise_based"] else " *END-BASED*"
        lock = f"{r['lockup_psi']:+.0f}" if r["lockup_psi"] is not None else "--"
        print(f"{(r['schlieren_video'] or '--'):>9} {r['sensor_video']:>7} "
              f"{r['set_pout_psig']:>5.0f} "
              f"{r['start_p0_psig']:>8.0f} ->{fin:>6.0f} "
              f"{r['duration_s']:>6.2f} {r['mdot_iso']:>7.1f} {r['mdot_adi']:>7.1f} "
              f"{r['mdot_best']:>7.1f} {r['cv_eff']:>5.2f} {r['droop_psi']:>6.1f} "
              f"{lock:>7} {r['A_seat_eff_mm2']:>6.2f} {r['nonlinear']:>10}{tag}")
    print("\nColumns: mdot g/s; droop = setpoint - dial mid (psig); lockup = rise Pout -")
    print("setpoint (psig); A_eff = effective choked seat area mm^2 at mean tank pressure.")
    print("NL = outlet gauge fell steadily through the test (no steady operating point);")
    print("for those runs the dial value is the midpoint of the fall.")

    # ------------------------------------------------------------------
    # Campaign statistics
    # ------------------------------------------------------------------
    banner(f"Campaign statistics (rise-based runs, N = {len(primary)})")
    fmt_stats("mdot isothermal (g/s)", [r["mdot_iso"] for r in primary])
    fmt_stats("mdot adiabatic (g/s)", [r["mdot_adi"] for r in primary])
    fmt_stats("mdot best (g/s)", [r["mdot_best"] for r in primary])
    fmt_stats("effective Cv (-)", [r["cv_eff"] for r in primary])
    fmt_stats("droop (psi)", [r["droop_psi"] for r in primary])
    fmt_stats("lockup rise (psi)", [r["lockup_psi"] for r in primary
                                    if r["lockup_psi"] is not None])
    fmt_stats("effective seat area (mm^2)", [r["A_seat_eff_mm2"] for r in primary])
    a = np.array([r["A_seat_eff_mm2"] for r in primary])
    print(f"  seat-area coefficient of variation     {a.std(ddof=1)/a.mean()*100:.0f}%")

    # ------------------------------------------------------------------
    # What sets the delivered flow? tank pressure vs setpoint
    # ------------------------------------------------------------------
    banner("Drivers of delivered flow (rise-based runs)")
    md = np.array([r["mdot_best"] for r in primary])
    pt = np.array([r["p_tank_mean_psia"] for r in primary])
    st = np.array([r["set_pout_psig"] for r in primary])

    def r2(y, yhat):
        ss_res = np.sum((y - yhat) ** 2)
        ss_tot = np.sum((y - y.mean()) ** 2)
        return 1.0 - ss_res / ss_tot

    # OLS vs tank pressure
    b1, b0 = np.polyfit(pt, md, 1)
    print(f"  mdot vs mean tank pressure : mdot = {b0:6.1f} + {b1*1000:5.2f}e-3 * P_tank"
          f"   R^2 = {r2(md, b0 + b1*pt):.2f}")
    # Proportional (seat-choked model: mdot = K * P_tank * A_eff)
    k_prop = np.sum(pt * md) / np.sum(pt * pt)
    A_prop = k_prop * 1e-3 / (K_CHOKE * PSI_TO_PA) * 1e6
    print(f"  proportional (seat-choked) : mdot = {k_prop*1000:5.2f}e-3 * P_tank"
          f"        R^2 = {r2(md, k_prop*pt):.2f}   -> A_seat = {A_prop:.2f} mm^2")
    # OLS vs setpoint
    c1, c0 = np.polyfit(st, md, 1)
    print(f"  mdot vs regulator setpoint : mdot = {c0:6.1f} + {c1:5.2f} * setpoint"
          f"      R^2 = {r2(md, c0 + c1*st):.2f}")
    # Two-variable OLS
    X = np.column_stack([pt, st, np.ones_like(pt)])
    coef, *_ = np.linalg.lstsq(X, md, rcond=None)
    yhat = X @ coef
    bp = coef[0] * pt.std(ddof=1) / md.std(ddof=1)
    bs = coef[1] * st.std(ddof=1) / md.std(ddof=1)
    print(f"  joint OLS                  : mdot = {coef[2]:.1f} + {coef[0]*1000:.2f}e-3*P_tank"
          f" + {coef[1]:.2f}*set   R^2 = {r2(md, yhat):.2f}")
    print(f"    standardized weights     : tank pressure {bp:+.2f}, setpoint {bs:+.2f}")

    banner("Delivered flow by installed spike")
    for spike in sorted({r["spike"] for r in primary}):
        grp = [r for r in primary if r["spike"] == spike]
        vals = [r["mdot_best"] for r in grp]
        status = sorted({r["spike_status"] for r in grp})
        print(f"  Spike {spike} ({len(grp)} runs, {'/'.join(status)}): "
              f"mdot_best mean {np.mean(vals):.1f} g/s, range "
              f"{min(vals):.1f}-{max(vals):.1f}")
    print("  Note: the mass balance is spike-independent; spike identity matters for")
    print("  per-spike shortfall and the delivered-envelope numbers, not for mdot itself.")

    # Nonlinear flag vs tank state
    nl = [r for r in primary if r["nonlinear"].lower().startswith("yes")]
    ln = [r for r in primary if not r["nonlinear"].lower().startswith("yes")]
    if nl and ln:
        print(f"\n  falling-outlet runs (flag) : {len(nl)} runs where the outlet gauge fell")
        print(f"    steadily through the test; mean start "
              f"{np.mean([r['start_psia'] for r in nl]):.0f} psia vs "
              f"{np.mean([r['start_psia'] for r in ln]):.0f} psia for steady-outlet runs")
        print(f"    mean droop (about the fall midpoint): "
              f"{np.mean([r['droop_psi'] for r in nl]):.1f} psi vs "
              f"{np.mean([r['droop_psi'] for r in ln]):.1f} psi (steady)")

    # Thermal-bias check: end-based vs rise-based isothermal
    bias = [(r["mdot_iso_end"] - r["mdot_iso"]) / r["mdot_iso"] * 100 for r in primary]
    print(f"\n  end-based (during-flow) isothermal mdot overshoots the rise-based value")
    print(f"  by {np.mean(bias):.0f}% on average (range {min(bias):.0f}-{max(bias):.0f}%)"
          f" -- the flow-transient gauge depression the Rise column removes.")

    # ------------------------------------------------------------------
    # Comparison with the prior 7-test reduction
    # ------------------------------------------------------------------
    banner("Re-extracted vs prior reduction (Three_Prong Table 2.4)")
    print(f"{'sensor':>7} {'prior m_best':>13} {'new m_best':>11} {'delta %':>8}")
    for r in runs:
        if r["sensor_video"] in PRIOR_MDOT_BEST:
            old = PRIOR_MDOT_BEST[r["sensor_video"]]
            d = (r["mdot_best"] - old) / old * 100
            print(f"{r['sensor_video']:>7} {old:>13.1f} {r['mdot_best']:>11.1f} {d:>+8.1f}")

    # ------------------------------------------------------------------
    # Results CSV
    # ------------------------------------------------------------------
    fields = ["schlieren_video", "sensor_video", "spike", "spike_status",
              "set_pout_psig", "dial_mid_psig",
              "start_p0_psig", "end_p0_psig", "rise_p0_psig", "duration_s",
              "rise_based", "mdot_iso", "mdot_adi", "mdot_best", "cv_eff",
              "droop_psi", "lockup_psi", "p_tank_mean_psia", "A_seat_eff_mm2",
              "nonlinear", "note"]
    with open(RESULTS_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in runs:
            w.writerow({k: (f"{r[k]:.2f}" if isinstance(r[k], float) else r[k])
                        for k in fields})
    print(f"\n[results] {RESULTS_CSV}")

    make_figures(primary, flagged, k_prop)

    # ------------------------------------------------------------------
    # Headline
    # ------------------------------------------------------------------
    m, s, med, lo, hi = stats([r["mdot_best"] for r in primary])
    banner("Headline")
    print(f"  Delivered mass flow, {len(primary)}-run campaign: "
          f"{m:.0f} +/- {s:.0f} g/s (best-estimate mean +/- 1 sigma), range {lo:.0f}-{hi:.0f} g/s.")
    print(f"  Isothermal/adiabatic campaign means: "
          f"{np.mean([r['mdot_iso'] for r in primary]):.0f} / "
          f"{np.mean([r['mdot_adi'] for r in primary]):.0f} g/s.")
    print(f"  Delivery depends weakly on BOTH tank pressure and setpoint (joint R^2 ~ 0.5;")
    print(f"  standardized weights ~ +0.6 / +0.4): the pure seat-choked proportional model")
    print(f"  (mdot ~ P_tank) does NOT hold across the survey -- effective seat area GROWS")
    print(f"  as the tank drains (regulator opens the seat to fight supply-pressure droop),")
    print(f"  flattening mdot against falling inlet pressure.")
    print(f"  Effective seat area ~ 2-4 mm^2 at high tank pressure, rising toward ~5-10 mm^2")
    print(f"  near empty -- all far below the 42-47 mm^2 required to choke Spike A.")


def make_figures(primary, flagged, k_prop):
    """Two figures: mdot vs tank pressure with seat-choked fit; per-run brackets."""
    plt.rcParams.update({
        "figure.facecolor": C_SURFACE, "axes.facecolor": C_SURFACE,
        "savefig.facecolor": C_SURFACE,
        "axes.edgecolor": C_AXIS, "axes.labelcolor": C_INK2,
        "xtick.color": C_MUTED, "ytick.color": C_MUTED,
        "text.color": C_INK, "font.size": 10.5,
        "font.family": "sans-serif",
        "axes.grid": True, "grid.color": C_GRID, "grid.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
    })

    # --- Figure 1: mdot vs mean tank pressure ---
    fig, ax = plt.subplots(figsize=(8.2, 5.6))
    lin = [r for r in primary if not r["nonlinear"].lower().startswith("yes")]
    non = [r for r in primary if r["nonlinear"].lower().startswith("yes")]
    for grp, color, marker, label in ((lin, C_SERIES1, "o", "steady outlet"),
                                      (non, C_SERIES6, "^", "falling outlet")):
        if not grp:
            continue
        x = [r["p_tank_mean_psia"] for r in grp]
        y = [r["mdot_best"] for r in grp]
        ylo = [r["mdot_best"] - r["mdot_adi"] for r in grp]
        yhi = [r["mdot_iso"] - r["mdot_best"] for r in grp]
        ax.errorbar(x, y, yerr=[ylo, yhi], fmt=marker, ms=8, color=color,
                    ecolor=color, elinewidth=1.6, capsize=3, linestyle="none",
                    markeredgecolor=C_SURFACE, markeredgewidth=1.2,
                    label=label, zorder=4)
    xf = np.linspace(0, max(r["p_tank_mean_psia"] for r in primary) * 1.06, 50)
    ax.plot(xf, k_prop * xf, color=C_INK2, lw=2, ls="--", zorder=3,
            label=f"seat-choked model  $\\dot m = K\\,P_{{tank}}A_{{eff}}$")
    # Selective direct labels: extremes only
    hi_run = max(primary, key=lambda r: r["mdot_best"])
    lo_run = min(primary, key=lambda r: r["mdot_best"])
    for r in (hi_run, lo_run):
        ax.annotate(r["sensor_video"], (r["p_tank_mean_psia"], r["mdot_best"]),
                    textcoords="offset points", xytext=(8, 6),
                    fontsize=9, color=C_INK2)
    ax.set_xlabel("Mean cylinder pressure during test (psia)")
    ax.set_ylabel("Delivered mass flow (g/s)")
    ax.set_title("Delivered mass flow vs tank pressure -- 2026-07 survey "
                 f"({len(primary)} runs)\nerror bars: adiabatic-isothermal bracket",
                 fontsize=11, color=C_INK)
    ax.set_xlim(0, xf.max())
    ax.set_ylim(0, None)
    ax.legend(loc="upper left", fontsize=9, framealpha=0.95)
    fig.tight_layout()
    p1 = os.path.join(HERE, "tank_decay_mdot_vs_tank_pressure.png")
    fig.savefig(p1, dpi=160)
    plt.close(fig)
    print(f"[figure]  {p1}")

    # --- Figure 2: per-run brackets, ordered by tank pressure ---
    ordered = sorted(primary, key=lambda r: r["p_tank_mean_psia"])
    fig, ax = plt.subplots(figsize=(8.2, 7.0))
    for i, r in enumerate(ordered):
        nlflag = r["nonlinear"].lower().startswith("yes")
        color = C_SERIES6 if nlflag else C_SERIES1
        ax.plot([r["mdot_adi"], r["mdot_iso"]], [i, i], color=color, lw=2,
                solid_capstyle="round", zorder=3)
        ax.plot(r["mdot_best"], i, "o", ms=8, color=color,
                markeredgecolor=C_SURFACE, markeredgewidth=1.2, zorder=4)
    labels = [f"{r['sensor_video']}  ({r['p_tank_mean_psia']:.0f} psia)"
              for r in ordered]
    ax.set_yticks(range(len(ordered)))
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel("Delivered mass flow (g/s): adiabatic - best - isothermal")
    ax.set_title("Per-run mass-flow brackets, ordered by mean tank pressure\n"
                 "blue = steady outlet, red = outlet fell through the test",
                 fontsize=11, color=C_INK)
    ax.set_xlim(0, None)
    ax.grid(axis="x")
    ax.grid(axis="y", alpha=0.0)
    fig.tight_layout()
    p2 = os.path.join(HERE, "tank_decay_run_brackets.png")
    fig.savefig(p2, dpi=160)
    plt.close(fig)
    print(f"[figure]  {p2}")


if __name__ == "__main__":
    main()
