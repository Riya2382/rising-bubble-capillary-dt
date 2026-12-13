"""
fig_diag.py -- figures for the time-step diagnosis and Hysing Case 2.

  fig8_diagnosis.png : (a) peak rise velocity vs mesh for every variant
                       (b) deviation from Hysing vs dt / capillary limit
  fig9_case2.png     : Hysing Case 2 rise velocity and centre of mass vs time
                       (needs the time series in ~/martian_of/diag/c2_*)

Reads results/diag*.json and results_v2/validation.json (all written by
diag.py and rerun_v2.py). Read-only: changes no data.

    python3 fig_diag.py
"""
import json
import math
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(ROOT, "results")
DIAG_RUNS = os.path.expanduser("~/martian_of/diag")

# same palette as analyse.py, so the figure set looks like one family;
# every series also gets its own marker + line style (identity never colour-only)
NAVY, RUST, SLATE, SAND = "#1E2761", "#B85042", "#50808E", "#C9A66B"
MUTED, INK = "#6B7A99", "#222222"

# Hysing et al. (2009) Table XII (Case 1, mean of 3 codes) and Table XIII
# (Case 2, TP2D at 1/h = 640)
REF1_VMAX, REF1_BAND = 0.2419, (0.2417, 0.2421)
REF2 = dict(v1=(0.7332, 0.2524), v2=(2.0705, 0.2434), yc=(3.0, 1.1380))

# Case 1 fluids, used for the capillary limit
RHO1, RHO2, SIGMA = 1000.0, 100.0, 24.5


def load(name):
    p = os.path.join(RES, name)
    return json.load(open(p)) if os.path.exists(p) else {}


def cap_dt(n):
    dx = 1.0 / n
    return math.sqrt((RHO1 + RHO2) * dx ** 3 / (4 * math.pi * SIGMA))


def actual_dt(n, maxCo, maxDeltaT, u=0.25):
    """Time step the solver actually takes near the velocity peak.
    ESTIMATE: CFL step with a peak cell velocity of ~0.25, capped by maxDeltaT."""
    return min(maxDeltaT, maxCo * (1.0 / n) / u)


# ------------------------------------------------------------------ data
d1, dcap, dt80 = load("diag.json"), load("diag_cap.json"), load("diag_t80.json")
dfine, dc2 = load("diag_fine.json"), load("diag_case2.json")
orig = json.load(open(os.path.join(RES, "validation.json")))

# (label, colour, marker, linestyle, [(n, run dict, maxCo, maxDeltaT)])
series = [
    ("original (maxCo 0.5)", RUST, "o", "-",
     [(n, orig.get(f"valid_n{n}"), 0.5, 0.01) for n in (40, 80, 160)]),
    ("maxCo 0.1", SAND, "s", "--",
     [(n, d1.get(f"co01_n{n}"), 0.1, 0.01) for n in (80, 160)]),
    ("MPLIC, maxCo 0.5", SLATE, "^", "-.",
     [(n, d1.get(f"mplic_n{n}"), 0.5, 0.01) for n in (80, 160)]),
    ("dt ≤ ½ capillary limit", NAVY, "D", "-",
     [(n, dcap.get(f"cap_n{n}"), 0.5, 0.5 * cap_dt(n)) for n in (80, 160)]),
    ("MPLIC + dt ≤ ½ capillary", NAVY, "v", ":",
     [(n, dcap.get(f"cap_mplic_n{n}"), 0.5, 0.5 * cap_dt(n)) for n in (80, 160)]
     + [(320, dfine.get("cap_mplic_n320"), 0.5, 0.5 * cap_dt(320))]),
]

fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.6))

# (a) v_max vs mesh
a = ax[0]
a.axhspan(*REF1_BAND, color=MUTED, alpha=0.25, lw=0)
a.axhline(REF1_VMAX, color=MUTED, lw=1, ls="--")
a.text(37, REF1_VMAX - 0.0004, "Hysing et al. (2009)", color=INK, fontsize=8.5,
       ha="left", va="top")
for label, c, m, ls, pts in series:
    pts = [(n, r) for n, r, *_ in pts if r and "v_max" in r]
    if not pts:
        continue
    n, v = zip(*[(n, r["v_max"]) for n, r in pts])
    a.plot(n, v, color=c, marker=m, ls=ls, lw=2, ms=8,
           markeredgecolor="white", markeredgewidth=1.2, label=label)
a.set_xscale("log", base=2)
a.set_xticks([40, 80, 160, 320])
a.set_xticklabels(["40×80", "80×160", "160×320", "320×640"])
a.set_xlabel("mesh")
a.set_ylabel("peak rise velocity $v_{max}$")
a.set_title("(a) original runs drift AWAY from the benchmark with refinement",
            fontsize=10.5)
a.grid(alpha=0.3)
a.legend(fontsize=8, loc="lower left", frameon=False)

# (b) deviation vs dt / capillary limit
b = ax[1]
# mesh is an ordered magnitude -> one hue, light to dark (not the series colours)
mesh_style = {40: ("o", "#A3B1D6"), 80: ("s", "#6F82B8"), 160: ("D", "#3A4C8A"),
              320: ("v", "#141B45")}
seen = set()
for label, c, m, ls, pts in series:
    for n, r, co, mdt in pts:
        if not r or "v_max" not in r:
            continue
        ratio = actual_dt(n, co, mdt) / cap_dt(n)
        dev = 100 * (r["v_max"] - REF1_VMAX) / REF1_VMAX
        mk, col = mesh_style[n]
        b.scatter(ratio, dev, marker=mk, color=col, s=70, edgecolor="white",
                  linewidth=1.2, zorder=3,
                  label=None if n in seen else f"{n}×{2*n}")
        seen.add(n)
for key, factor in (("cap25_n80", 0.25), ("outer3_n80", 0.5), ("cn09_n80", 0.5)):
    r = dt80.get(key)
    if r and "v_max" in r:
        b.scatter(factor, 100 * (r["v_max"] - REF1_VMAX) / REF1_VMAX,
                  marker="s", color=mesh_style[80][1], s=70, edgecolor="white", linewidth=1.2,
                  zorder=3)
b.axvline(1.0, color=RUST, lw=1, ls="--")
b.text(1.05, b.get_ylim()[0] if False else -5.3, "capillary\nlimit", color=INK,
       fontsize=8.5, va="bottom")
b.axhline(0, color=MUTED, lw=1)
b.set_xscale("log")
b.set_xlabel("time step / Brackbill capillary limit  (estimated at the velocity peak)")
b.set_ylabel("$v_{max}$ deviation from Hysing [%]")
b.set_title("(b) the error collapses once dt respects the capillary limit",
            fontsize=10.5)
b.grid(alpha=0.3)
b.legend(title="mesh", fontsize=8, title_fontsize=8, loc="lower left",
         frameon=False)
fig.suptitle("Diagnosis: the mesh divergence was a capillary time-step violation "
             "(Hysing Case 1)", fontsize=12.5, fontweight="bold")
fig.text(0.5, 0.005, "Residual ≈2% offset is mesh- and time-step-insensitive "
         "(dt/4, 3 outer correctors, Crank–Nicolson all within 0.2%): "
         "attributed to the VoF/CSF interface model.",
         ha="center", fontsize=8.5, color=MUTED)
fig.tight_layout(rect=[0, 0.03, 1, 0.93])
fig.savefig(os.path.join(ROOT, "fig8_diagnosis.png"), dpi=160)
print("wrote fig8_diagnosis.png")

# ------------------------------------------------------------------ Case 2
runs = [("c2_comp", "interface compression", SLATE, "--"),
        ("c2_mplic", "MPLIC", NAVY, "-")]
have = [os.path.exists(os.path.join(DIAG_RUNS, f"{k}_n{n}", "series.json"))
        for k, *_ in runs for n in (80, 160)]
if not any(have):
    print("no Case 2 time series under ~/martian_of/diag -- skipping fig9")
else:
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.4))
    for k, lab, c, ls in runs:
        for n, lw, alpha in ((80, 1.4, 0.55), (160, 2.2, 1.0)):
            p = os.path.join(DIAG_RUNS, f"{k}_n{n}", "series.json")
            if not os.path.exists(p):
                continue
            s = json.load(open(p))
            t = np.array(s["t"])
            ax[0].plot(t, s["v"], color=c, ls=ls, lw=lw, alpha=alpha,
                       label=f"{lab}, {n}×{2*n}")
            ax[1].plot(t, s["yc"], color=c, ls=ls, lw=lw, alpha=alpha,
                       label=f"{lab}, {n}×{2*n}")
    for key in ("v1", "v2"):
        ax[0].plot(*REF2[key], marker="o", ms=9, color=RUST,
                   markeredgecolor="white", markeredgewidth=1.2, zorder=4,
                   label="Hysing (TP2D, 1/h = 640)" if key == "v1" else None)
    ax[1].plot(*REF2["yc"], marker="o", ms=9, color=RUST,
               markeredgecolor="white", markeredgewidth=1.2, zorder=4,
               label="Hysing (TP2D, 1/h = 640)")
    ax[0].set_title("(a) rise velocity: first peak ≈2.5% low, second ≈6% low and early", fontsize=10.5)
    ax[1].set_title("(b) centre of mass: converging toward the reference",
                    fontsize=10.5)
    for a_, yl in zip(ax, ("rise velocity", "centre of mass $y_c$")):
        a_.set_xlabel("time"); a_.set_ylabel(yl); a_.grid(alpha=0.3)
        a_.legend(fontsize=8, frameon=False, loc="lower right")
    fig.suptitle("Hysing Case 2 (density ratio 1000, Eo 125), capillary-limited dt",
                 fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(os.path.join(ROOT, "fig9_case2.png"), dpi=160)
    print("wrote fig9_case2.png")
