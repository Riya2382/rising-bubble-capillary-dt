"""
analyse.py — figures and numbers from the completed campaign.

Run after RERUN.sh finishes:      python3 analyse.py

Produces, next to this script:
    fig1_validation.png   benchmark quantities + mesh convergence
    fig2_gravity.png      reduced-gravity sweep, g/g0 = 1, 0.38, 0.17
    fig3_uq.png           surrogate, distribution, Sobol indices
    fig4_fidelity.png     do the UQ conclusions survive a finer mesh?
    RESULTS.txt           every number quoted in the figures
"""

import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import post
from gp import GP, loo, sobol

ROOT = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.expanduser("~/martian_of/runs")
RES = os.path.join(ROOT, "results")

NAVY, RUST, SLATE, SAND = "#1E2761", "#B85042", "#50808E", "#C9A66B"
MUTED = "#6B7A99"

# Values transcribed from Table XII, page 1275 of the paper (test case 1, all
# three groups on their finest grids). Stored as (min, max) ACROSS the three
# independent codes rather than as single numbers, because that spread is the
# honest statement of what agreement is achievable: three well-resolved codes
# using different methods still differ from each other, and no VoF result
# should be expected to sit closer to any one of them than they sit to
# each other.
#
#                     TP2D      FreeLIFE   MooNMD
#   circ_min          0.9013    0.9011     0.9013
#   t(circ_min)       1.9041    1.8750     1.9000
#   v_max             0.2417    0.2421     0.2417
#   t(v_max)          0.9213    0.9313     0.9239
#   yc(t=3)           1.0813    1.0799     1.0817
#
# The paper's own summary: "the minimum circularity will have a value of
# 0.9012 +/- 0.0001 around t = 1.9" (p.1274).
REFERENCE = {
    "source": "Hysing et al. (2009), Int. J. Numer. Meth. Fluids 60:1259-1288, "
              "Table XII p.1275 - test case 1, finest grids",
    "circ_min": (0.9011, 0.9013),
    "t_circ_min": (1.8750, 1.9041),
    "v_max": (0.2417, 0.2421),
    "t_vmax": (0.9213, 0.9313),
    "yc_end": (1.0799, 1.0817),
}


def _mid(k):
    lo, hi = REFERENCE[k]
    return 0.5 * (lo + hi)


def _dev(val, k):
    """Signed % deviation from the midpoint of the reference band."""
    m = _mid(k)
    return 100.0 * (val - m) / m


def load(name):
    p = os.path.join(RES, name)
    return json.load(open(p)) if os.path.exists(p) else None


def series(case):
    return post.analyse(os.path.join(RUNS, case))


def contour_xy(A2, Lx, Ly):
    """alpha = 0.5 contour, for drawing bubble outlines."""
    ny, nx = A2.shape
    x = (np.arange(nx) + 0.5) * Lx / nx
    y = (np.arange(ny) + 0.5) * Ly / ny
    cs = plt.contour(x, y, A2, levels=[0.5])
    segs = []
    try:                                    # matplotlib >= 3.8
        segs = [p.vertices for p in cs.get_paths()]
    except AttributeError:                  # older
        for c in cs.collections:
            segs += [p.vertices for p in c.get_paths()]
    plt.close()
    return segs


OUT = []


def say(s=""):
    print(s)
    OUT.append(str(s))


# =========================================================== 1. validation
def fig_validation():
    v = load("validation.json")
    if not v:
        say("no validation.json"); return
    say("\n=== VALIDATION: Hysing Case 1 (Re=35, Eo=10) ===")
    names = sorted(v, key=lambda k: int(k.split("n")[-1]))
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.3))
    cols = [SLATE, SAND, NAVY]

    say(f"{'mesh':>10} {'circ_min':>10} {'v_term':>10} {'v_max':>10} "
        f"{'yc_end':>10} {'circ0':>8} {'dArea':>10} {'wall/s':>8}")
    for k, c in zip(names, cols):
        r = series(k)
        s = v[k]
        n = int(k.split("n")[-1])
        say(f"{n:>5}x{2*n:<4} {s['circ_min']:>10.4f} {s.get('v_term',float('nan')):>10.4f} "
            f"{s.get('v_max',float('nan')):>10.4f} {s['yc_end']:>10.4f} "
            f"{s.get('circ0',float('nan')):>8.4f} {s['area_drift']:>10.1e} "
            f"{s.get('wall',float('nan')):>8.1f}")
        ax[0].plot(r["t"], r["circ"], color=c, lw=1.8, label=f"{n}x{2*n}")
        ax[1].plot(r["t"], r["v"], color=c, lw=1.8, label=f"{n}x{2*n}")
        ax[2].plot(r["t"], r["yc"], color=c, lw=1.8, label=f"{n}x{2*n}")

    # Reference values are SCALARS AT SPECIFIC TIMES -- a minimum, a maximum
    # and an endpoint -- not levels that hold for all t. Drawing them as
    # full-width horizontal lines would imply the benchmark predicts a
    # constant, which it does not. They are plotted as points at their correct
    # times, with error bars giving the spread across the three benchmark
    # codes in BOTH the value and the time at which it occurs.
    def refpoint(a_, tkey, vkey, label):
        if tkey is None:
            t_mid, t_err = 3.0, None
        else:
            tlo, thi = REFERENCE[tkey]
            t_mid, t_err = 0.5 * (tlo + thi), 0.5 * (thi - tlo)
        vlo, vhi = REFERENCE[vkey]
        v_mid, v_err = 0.5 * (vlo + vhi), 0.5 * (vhi - vlo)
        a_.errorbar(t_mid, v_mid,
                    yerr=max(v_err, 1e-9), xerr=t_err,
                    fmt="o", ms=8, mfc="none", mew=2.0,
                    color=RUST, ecolor=RUST, elinewidth=1.6, capsize=5,
                    zorder=5, label=label)
        a_.axhline(v_mid, ls=":", color=RUST, lw=1.0, alpha=0.55, zorder=0)

    refpoint(ax[0], "t_circ_min", "circ_min", "Hysing et al. (2009)\nminimum")
    refpoint(ax[1], "t_vmax", "v_max", "Hysing et al. (2009)\nmaximum")
    refpoint(ax[2], None, "yc_end", "Hysing et al. (2009)\nat $t=3$")

    # deviation table
    say("")
    say("Deviation from the Hysing reference band "
        "(midpoint of the three benchmark codes):")
    say(f"{'mesh':>10} {'circ_min':>20} {'v_max':>20} {'yc(t=3)':>20}")
    for k in names:
        s = v[k]
        n = int(k.split("n")[-1])
        say(f"{n:>5}x{2*n:<4} "
            f"{s['circ_min']:>9.4f} ({_dev(s['circ_min'],'circ_min'):+5.2f}%) "
            f"{s.get('v_max',float('nan')):>9.4f} "
            f"({_dev(s.get('v_max',float('nan')),'v_max'):+5.2f}%) "
            f"{s['yc_end']:>9.4f} ({_dev(s['yc_end'],'yc_end'):+5.2f}%)")
    say(f"reference  {_mid('circ_min'):>9.4f}           "
        f"{_mid('v_max'):>9.4f}           {_mid('yc_end'):>9.4f}")
    say(f"source: {REFERENCE['source']}")

    for a, t in zip(ax, ["circularity", "rise velocity",
                         "centre of mass $y_c$"]):
        a.set_xlabel("time"); a.set_ylabel(t); a.grid(alpha=0.3)
        a.legend(fontsize=8)
    ax[0].set_title("(a) circularity")
    ax[1].set_title("(b) rise velocity")
    ax[2].set_title("(c) centre of mass")

    # (c) is only interesting at the endpoint -- add a zoom there.
    # Placed low-left so it clears both the panel title and the legend, and
    # scaled tightly around the curves and the reference so the ~2% gap is
    # actually visible rather than lost in a mostly-empty box.
    axi = ax[2].inset_axes([0.09, 0.38, 0.44, 0.36])
    for k, c in zip(names, cols):
        r = series(k)
        axi.plot(r["t"], r["yc"], color=c, lw=1.6)
    vlo, vhi = REFERENCE["yc_end"]
    axi.errorbar(3.0, 0.5 * (vlo + vhi), yerr=max(0.5 * (vhi - vlo), 1e-9),
                 fmt="o", ms=6, mfc="none", mew=1.8, color=RUST,
                 ecolor=RUST, capsize=4, zorder=5)
    axi.set_xlim(2.70, 3.06)
    axi.set_ylim(1.035, 1.095)
    axi.set_yticks([1.04, 1.06, 1.08])
    axi.set_xticks([2.8, 3.0])
    axi.tick_params(labelsize=7)
    axi.grid(alpha=0.3)
    axi.text(0.04, 0.90, "endpoint", transform=axi.transAxes,
             fontsize=7.5, color=MUTED, va="top")

    fig.text(0.5, 0.008,
             "reference marker = mean of the three benchmark codes "
             "(TP2D / FreeLIFE / MooNMD); error bars = spread between them. "
             "Hysing et al. 2009, Table XII",
             ha="center", fontsize=8.5, color=MUTED)
    fig.suptitle("Validation against the Hysing 2D rising-bubble benchmark "
                 "(test case 1: Re 35, Eo 10)",
                 fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0.035, 1, 0.93])
    fig.savefig(os.path.join(ROOT, "fig1_validation.png"), dpi=160)
    say("wrote fig1_validation.png")


# =========================================================== 2. gravity
def fig_gravity():
    g = load("gravity.json")
    if not g:
        say("no gravity.json"); return
    say("\n=== GRAVITY SWEEP (Ly=4, t_end=8) ===")
    # g is given as a fraction of the benchmark gravity g0 = 0.98 (the
    # ratios 3.71/9.81 and 1.62/9.81 used in driver.py). Hysing fluids,
    # density ratio 10: an Eo/Re sweep, not a model of a real Martian bubble.
    cases = [("grav_earth", "g0", 1.00, NAVY),
             ("grav_mars", "0.38 g0", 0.38, RUST),
             ("grav_moon", "0.17 g0", 0.17, SLATE)]
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.5))

    say(f"{'case':>7} {'g/g0':>6} {'Eo':>7} {'v_term':>9} {'v/vE':>7} "
        f"{'drift':>8} {'circ_min':>9}")
    vE = None
    for key, lab, gg, c in cases:
        if key not in g:
            continue
        r = series(key); s = g[key]
        Eo = r["params"]["Eo"]
        vt = s.get("v_term", np.nan)
        if key == "grav_earth":
            vE = vt
        say(f"{lab:>7} {gg:>6.2f} {Eo:>7.3f} {vt:>9.5f} "
            f"{(vt/vE if vE else np.nan):>7.3f} {s.get('v_drift',np.nan):>8.4f} "
            f"{s['circ_min']:>9.4f}")
        ax[0].plot(r["t"], r["yc"], color=c, lw=2, label=f"g = {lab}, Eo = {Eo:.1f}")
        ax[1].plot(r["t"], r["v"], color=c, lw=2, label=lab)

        A2 = None
        ts = post.time_dirs(os.path.join(RUNS, key))
        kind, a = post.read_field(os.path.join(RUNS, key, ts[-1][1],
                                               "alpha.water"))
        p = r["params"]
        A2 = a.reshape(int(p["ny"]), int(p["nx"]))
        # Keep only the longest contour segment (the bubble itself; short
        # stray segments can appear where alpha grazes 0.5 in the wake) and
        # recentre on the TRUE centroid from the field integral rather than
        # the mean of the polyline vertices -- vertex spacing is not uniform,
        # so the vertex mean is not the centroid and shifts the outline.
        segs = contour_xy(A2, p["Lx"], p["Ly"])
        if segs:
            seg = max(segs, key=len).copy()
            seg[:, 1] -= r["yc"][-1]
            seg[:, 0] -= p["Lx"] / 2.0
            ax[2].plot(seg[:, 0], seg[:, 1], color=c, lw=2,
                       label=f"{lab}  circ={s['circ_min']:.3f}")

    ax[0].set_xlabel("time"); ax[0].set_ylabel("$y_c$")
    ax[0].set_title("(a) rise trajectories"); ax[0].legend(fontsize=9)
    ax[1].set_xlabel("time"); ax[1].set_ylabel("rise velocity")
    ax[1].set_title("(b) approach to terminal velocity"); ax[1].legend(fontsize=9)
    ax[2].set_aspect("equal"); ax[2].set_xlabel("x - x_c"); ax[2].set_ylabel("y - y_c")
    ax[2].set_title("(c) final shapes at t=8 (recentred)")
    ax[2].legend(fontsize=8, loc="upper right")
    ax[2].set_xlim(-0.45, 0.45); ax[2].set_ylim(-0.35, 0.35)
    ax[2].set_xticks([-0.4, -0.2, 0, 0.2, 0.4])
    for a in ax:
        a.grid(alpha=0.3)
    fig.suptitle("Same bubble, three gravities: lower Eotvos number means "
                 "less deformation and slower rise",
                 fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(os.path.join(ROOT, "fig2_gravity.png"), dpi=160)
    say("wrote fig2_gravity.png")


# =========================================================== 3. UQ
def fig_uq():
    d = load("uq.json")
    if not d:
        say("no uq.json"); return
    say("\n=== UQ ENSEMBLE (g = 0.38 g0, 30 LHS runs, nx=40) ===")
    U = np.array(d["U"]); X = np.array(d["X"])
    runs = d["runs"]; keys = sorted(runs)
    y = np.array([runs[k].get("v_term", np.nan) for k in keys])
    drift = np.array([runs[k].get("v_drift", np.nan) for k in keys])
    ok = np.isfinite(y)
    say(f"runs: {len(keys)}   usable: {ok.sum()}   "
        f"max plateau drift: {np.nanmax(drift):.4f}")
    U, y = U[ok], y[ok]

    g = GP().fit(U, y)
    pred = loo(U, y)
    rmse = np.sqrt(np.mean((pred - y) ** 2))
    say(f"GP length scales: {np.round(g.ls,3)}  s_n={np.sqrt(g.sn2):.2e}")
    say(f"LOO RMSE = {rmse:.5f}  ({100*rmse/np.mean(y):.2f}% of mean)")

    rng = np.random.default_rng(1)
    mc = g.predict(rng.random((200000, 3)))
    say(f"v_term at 0.38 g0: mean {mc.mean():.4f}  sd {mc.std():.4f}  "
        f"90% CI [{np.percentile(mc,5):.4f}, {np.percentile(mc,95):.4f}]")

    S1, ST, S1ci, STci = sobol(lambda u: g.predict(u), 3, 40000, rng)
    for j, n_ in enumerate(d["names"]):
        say(f"  {n_:>6}: S1={S1[j]:6.3f} [{S1ci[0,j]:+.3f},{S1ci[1,j]:+.3f}]   "
            f"ST={ST[j]:6.3f} [{STci[0,j]:+.3f},{STci[1,j]:+.3f}]")
    say("  (indices are Monte Carlo estimates; brackets are 95% bootstrap CIs."
        " Values slightly outside [0,1] are estimator noise, not physics.)")

    fig, ax = plt.subplots(1, 3, figsize=(14, 4.4))
    lim = [min(y.min(), pred.min()), max(y.max(), pred.max())]
    ax[0].plot(lim, lim, "--", color="#999")
    ax[0].plot(y, pred, "o", color=NAVY, ms=7)
    ax[0].set_xlabel("interFoam $v_{term}$"); ax[0].set_ylabel("GP leave-one-out")
    ax[0].set_title(f"(a) surrogate quality\nLOO RMSE = {rmse:.4f} "
                    f"({100*rmse/np.mean(y):.1f}%)")
    ax[1].hist(mc, bins=80, color=RUST, density=True, alpha=0.85)
    ax[1].axvline(mc.mean(), color=NAVY, lw=2)
    for p_ in (5, 95):
        ax[1].axvline(np.percentile(mc, p_), color=SLATE, ls="--", lw=1.4)
    ax[1].set_xlabel("terminal rise velocity at g = 0.38 g$_0$")
    ax[1].set_ylabel("density")
    ax[1].set_title(f"(b) statistical prediction\nmean {mc.mean():.3f}, "
                    f"90% CI [{np.percentile(mc,5):.3f}, "
                    f"{np.percentile(mc,95):.3f}]")
    xp = np.arange(3); w = 0.36
    e1 = np.abs(S1ci - S1); eT = np.abs(STci - ST)
    ax[2].bar(xp - w/2, S1, w, color=NAVY, label="first order $S_1$",
              yerr=e1, capsize=4, ecolor="#444")
    ax[2].bar(xp + w/2, ST, w, color=RUST, label="total $S_T$",
              yerr=eT, capsize=4, ecolor="#444")
    ax[2].set_xticks(xp)
    ax[2].set_xticklabels([r"$\sigma$", r"$\mu$", r"$R_0$"], fontsize=13)
    ax[2].set_ylabel("Sobol index")
    ax[2].set_title("(c) which unknown drives the spread?")
    ax[2].legend(fontsize=9)
    for a in ax:
        a.grid(alpha=0.3)
    fig.suptitle("UQ pipeline: 30 interFoam runs -> GP surrogate -> "
                 "200,000-sample prediction + sensitivity",
                 fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(os.path.join(ROOT, "fig3_uq.png"), dpi=160)
    say("wrote fig3_uq.png")
    return U, y, g, S1, ST


# =========================================================== 4. fidelity
def fig_fidelity(uqpack):
    f = load("fidelity.json")
    d = load("uq.json")
    if not f or not d or uqpack is None:
        say("no fidelity.json -- skipping"); return
    say("\n=== FIDELITY CHECK (same designs at nx=80) ===")
    idx = f["idx"]; fr = f["runs"]
    runs = d["runs"]
    ck, fk = [], []
    for i in idx:
        a = runs.get(f"uq_{i:03d}", {}).get("v_term", np.nan)
        b = fr.get(f"fid_{i:03d}", {}).get("v_term", np.nan)
        ck.append(a); fk.append(b)
    ck, fk = np.array(ck), np.array(fk)
    m = np.isfinite(ck) & np.isfinite(fk)
    rel = (fk[m] - ck[m]) / ck[m]
    say(f"coarse vs fine, n={m.sum()}: mean rel. diff {rel.mean()*100:+.2f}%, "
        f"max |diff| {np.abs(rel).max()*100:.2f}%")
    say(f"correlation: {np.corrcoef(ck[m], fk[m])[0,1]:.4f}")

    fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.4))
    lim = [min(ck[m].min(), fk[m].min()), max(ck[m].max(), fk[m].max())]
    ax[0].plot(lim, lim, "--", color="#999")
    ax[0].plot(ck[m], fk[m], "o", color=RUST, ms=8)
    ax[0].set_xlabel("$v_{term}$ at 40x160 (ensemble mesh)")
    ax[0].set_ylabel("$v_{term}$ at 80x320")
    ax[0].set_title(f"(a) coarse vs fine\nmean offset {rel.mean()*100:+.2f}%")
    ax[0].grid(alpha=0.3)

    ax[1].bar(np.arange(m.sum()), rel * 100, color=SLATE)
    ax[1].axhline(0, color="k", lw=0.8)
    ax[1].set_xlabel("design point"); ax[1].set_ylabel("relative difference [%]")
    ax[1].set_title("(b) per-design fidelity error")
    ax[1].grid(alpha=0.3, axis="y")
    fig.suptitle("Do the UQ conclusions survive a 2x finer mesh?",
                 fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(os.path.join(ROOT, "fig4_fidelity.png"), dpi=160)
    say("wrote fig4_fidelity.png")


if __name__ == "__main__":
    fig_validation()
    fig_gravity()
    pack = fig_uq()
    fig_fidelity(pack)
    with open(os.path.join(ROOT, "RESULTS.txt"), "w") as fh:
        fh.write("\n".join(OUT) + "\n")
    say("\nwrote RESULTS.txt")
