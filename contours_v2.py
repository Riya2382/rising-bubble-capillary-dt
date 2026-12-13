"""
contours_v2.py -- interface contours from the CORRECTED runs (dt capped at
half the capillary limit), overlaid on Hysing's published reference shapes.

  fig10_shape_vs_hysing.png : bubble outline (alpha = 0.5) at t = 3
                              (a) Case 1, three meshes  vs  TP2D reference
                              (b) Case 2, compression and MPLIC vs TP2D
  fig11_regime_fields.png   : reduced-gravity sweep (Eo = 10, 3.8, 1.7)
                              top: interface every 2 time units
                              bottom: |u| at t = 8 with the interface on top

Reference shapes: download once (they are not bundled) into hysing_ref/:
    mkdir -p hysing_ref && cd hysing_ref
    B=https://wwwold.mathematik.tu-dortmund.de/~featflow/media/bubble/shapes
    curl -O $B/c1g1l7s.txt && curl -O $B/c2g1l8s.txt && cd ..
If they are missing, the figure is drawn without the overlay and says so.

Reads (never writes) ~/martian_of_v2/runs and ~/martian_of/diag.
    python3 contours_v2.py
"""
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import post
from contours import grid, alpha_at, field, pick_times

ROOT = os.path.dirname(os.path.abspath(__file__))
V2 = os.path.expanduser("~/martian_of_v2/runs")
DIAG = os.path.expanduser("~/martian_of/diag")
REFDIR = os.path.join(ROOT, "hysing_ref")

NAVY, RUST, SLATE, SAND = "#1E2761", "#B85042", "#50808E", "#C9A66B"
MUTED = "#6B7A99"


def ref_shape(fname):
    """Hysing reference interface points: first two numeric columns (x, y)."""
    p = os.path.join(REFDIR, fname)
    if not os.path.exists(p):
        return None
    pts = []
    for line in open(p, errors="ignore"):
        try:
            vals = [float(v) for v in line.replace(",", " ").split()]
        except ValueError:
            continue
        if len(vals) >= 2:
            pts.append(vals[:2])
    return np.array(pts) if pts else None


def outline(ax, case, t_want, **kw):
    if not os.path.isdir(case):
        return False
    p, nx, ny = grid(case)
    t, d = pick_times(case, [t_want])[0]
    A2 = alpha_at(case, d)
    if A2 is None or abs(t - t_want) > 1e-6:
        return False
    x = (np.arange(nx) + 0.5) * p["Lx"] / nx
    y = (np.arange(ny) + 0.5) * p["Ly"] / ny
    ax.contour(x, y, A2, levels=[0.5], **kw)
    return True


def overlay_ref(ax, fname, missing):
    r = ref_shape(fname)
    if r is None:
        missing.append(fname)
        return
    ax.plot(r[:, 0], r[:, 1], ls="none", marker="o", ms=2.2, color=RUST,
            alpha=0.8, zorder=5)
    ax.plot([], [], ls="none", marker="o", ms=5, color=RUST,
            label="Hysing et al. 2009 (TP2D, finest grid)")


# ------------------------------------------------------------- fig 10
def fig_shape_vs_hysing():
    fig, ax = plt.subplots(1, 2, figsize=(12, 6.2))
    missing = []

    a = ax[0]
    for n, c, lw in ((40, SAND, 1.4), (80, SLATE, 1.8), (160, NAVY, 2.4)):
        if outline(a, os.path.join(V2, f"valid_n{n}"), 3.0,
                   colors=[c], linewidths=lw):
            a.plot([], [], color=c, lw=lw, label=f"this work, {n}×{2*n}")
    overlay_ref(a, "c1g1l7s.txt", missing)
    a.set_xlim(0.1, 0.9); a.set_ylim(0.8, 1.6)
    a.set_title("(a) Case 1 (ρ₁/ρ₂ = 10, Eo = 10) at t = 3", fontsize=10.5)

    a = ax[1]
    for key, c, ls, lab in (("c2_comp_n160", SLATE, "--", "interface compression"),
                            ("c2_mplic_n160", NAVY, "-", "MPLIC")):
        if outline(a, os.path.join(DIAG, key), 3.0, colors=[c], linewidths=2.2,
                   linestyles=ls):
            a.plot([], [], color=c, lw=2.2, ls=ls, label=f"this work, {lab}, 160×320")
    overlay_ref(a, "c2g1l8s.txt", missing)
    a.set_xlim(0.0, 1.0); a.set_ylim(0.35, 1.6)
    a.set_title("(b) Case 2 (ρ₁/ρ₂ = 1000, Eo = 125) at t = 3", fontsize=10.5)

    for a in ax:
        a.set_aspect("equal"); a.set_xlabel("x"); a.set_ylabel("y")
        a.grid(alpha=0.25)
        a.legend(fontsize=8, frameon=False, loc="upper left")
    title = "Bubble shape at t = 3 against the Hysing benchmark (corrected time step)"
    fig.suptitle(title, fontsize=12.5, fontweight="bold")
    if missing:
        fig.text(0.5, 0.005, "Reference shapes not found in hysing_ref/ "
                 f"({', '.join(missing)}): overlay omitted. See the script header.",
                 ha="center", fontsize=8.5, color=RUST)
    fig.tight_layout(rect=[0, 0.05, 1, 0.94])
    fig.savefig(os.path.join(ROOT, "fig10_shape_vs_hysing.png"), dpi=160)
    print("wrote fig10_shape_vs_hysing.png"
          + (f"  (no reference overlay: {missing})" if missing else ""))


# ------------------------------------------------------------- fig 11
def fig_regime_fields():
    cases = [("grav_earth", "g = g₀,  Eo = 10"),
             ("grav_mars", "g = 0.38 g₀,  Eo = 3.8"),
             ("grav_moon", "g = 0.17 g₀,  Eo = 1.7")]
    cases = [c for c in cases if os.path.isdir(os.path.join(V2, c[0]))]
    if not cases:
        print("skip fig11: no gravity cases in ~/martian_of_v2/runs"); return
    times = [0, 2, 4, 6, 8]
    tcol = plt.cm.viridis(np.linspace(0.1, 0.9, len(times)))

    fig = plt.figure(figsize=(3.6 * len(cases) + 1.0, 10.5))
    gs = fig.add_gridspec(2, len(cases) + 1, height_ratios=[1.55, 1],
                          width_ratios=[1] * len(cases) + [0.06])
    vmax, store = 0.0, []
    for j, (key, lab) in enumerate(cases):
        case = os.path.join(V2, key)
        p, nx, ny = grid(case)
        x = (np.arange(nx) + 0.5) * p["Lx"] / nx
        y = (np.arange(ny) + 0.5) * p["Ly"] / ny

        a = fig.add_subplot(gs[0, j])
        for (t, d), c in zip(pick_times(case, times), tcol):
            A2 = alpha_at(case, d)
            if A2 is not None:
                a.contour(x, y, A2, levels=[0.5], colors=[c], linewidths=1.8)
                if j == 0:
                    a.plot([], [], color=c, lw=1.8, label=f"t = {t:g}")
        a.set_xlim(0, p["Lx"]); a.set_ylim(0, p["Ly"]); a.set_aspect("equal")
        a.set_title(lab, fontsize=10.5)
        a.set_xticks([0, 0.5, 1]); a.set_xlabel("x")
        if j == 0:
            a.set_ylabel("y"); a.legend(fontsize=8, frameon=False, loc="upper left")

        t, d = post.time_dirs(case)[-1]
        A2, r = alpha_at(case, d), field(case, d, "U")
        if A2 is None or r is None or r[0] != "vector":
            store.append(None); continue
        mag = np.hypot(r[1][:, 0], r[1][:, 1]).reshape(ny, nx)
        vmax = max(vmax, np.percentile(mag, 99.5))
        gas = 1.0 - A2
        yc = (gas.sum(axis=1) * y).sum() / gas.sum()
        store.append((j, x, y, A2, mag, yc, t))

    im = None
    for s in store:
        if s is None:
            continue
        j, x, y, A2, mag, yc, t = s
        a = fig.add_subplot(gs[1, j])
        im = a.pcolormesh(x, y, mag, cmap="magma", vmin=0, vmax=vmax,
                          shading="auto", rasterized=True)
        a.contour(x, y, A2, levels=[0.5], colors=["#8FE3FF"], linewidths=1.6)
        a.set_xlim(0, 1); a.set_ylim(yc - 0.55, yc + 0.45); a.set_aspect("equal")
        a.set_xticks([0, 0.5, 1]); a.set_xlabel("x")
        a.set_title(f"|u| at t = {t:g}", fontsize=10)
        if j == 0:
            a.set_ylabel("y")
    if im is not None:
        fig.colorbar(im, cax=fig.add_subplot(gs[1, -1]), label="|u|")

    fig.suptitle("Reduced-gravity sweep (Hysing fluids, ρ₁/ρ₂ = 10): lower Eo, "
                 "slower and rounder bubbles", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(os.path.join(ROOT, "fig11_regime_fields.png"), dpi=160)
    print("wrote fig11_regime_fields.png")


if __name__ == "__main__":
    fig_shape_vs_hysing()
    fig_regime_fields()
