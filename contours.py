"""
contours.py — field visualisations of the bubble.

The summary figures show numbers; these show the actual flow, which is what
an audience wants to see first.

Produces:
  fig5_shape_evolution.png  Hysing benchmark: interface outline vs time,
                            and the three mesh levels overlaid at t = 3
  fig6_gravity_fields.png   filled phase field, Earth / Mars / Moon,
                            four times each -- the bubble rising at
                            visibly different rates
  fig7_velocity.png         velocity magnitude with the interface drawn on
                            top, Earth vs Mars at their terminal state

Run after driver.py:   python3 contours.py
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

import post

ROOT = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.expanduser("~/martian_of/runs")

NAVY, RUST, SLATE = "#1E2761", "#B85042", "#50808E"

# liquid -> gas colourmap: pale liquid, saturated gas, so the bubble reads
# immediately without a legend
CM = LinearSegmentedColormap.from_list(
    "phase", ["#B85042", "#E8C4BC", "#DCE6F0", "#25406B"])


def grid(case):
    p = post.read_params(case)
    nx, ny = int(p["nx"]), int(p["ny"])
    return p, nx, ny


def field(case, tdir, name):
    f = os.path.join(case, tdir, name)
    if not os.path.isfile(f):
        return None
    return post.read_field(f)


def alpha_at(case, tdir):
    p, nx, ny = grid(case)
    r = field(case, tdir, "alpha.water")
    if r is None or r[0] == "uniform":
        return None
    return r[1].reshape(ny, nx)


def pick_times(case, wanted):
    """Nearest available time directory to each wanted time."""
    ts = post.time_dirs(case)
    out = []
    for w in wanted:
        t, d = min(ts, key=lambda td: abs(td[0] - w))
        out.append((t, d))
    return out


def outline(A2, p, ax, **kw):
    ny, nx = A2.shape
    x = (np.arange(nx) + 0.5) * p["Lx"] / nx
    y = (np.arange(ny) + 0.5) * p["Ly"] / ny
    ax.contour(x, y, A2, levels=[0.5], **kw)


# ------------------------------------------------------- fig 5
def fig_shape_evolution():
    case = os.path.join(RUNS, "valid_n160")
    if not os.path.isdir(case):
        print("skip fig5: no valid_n160"); return
    p, nx, ny = grid(case)
    times = pick_times(case, [0.0, 0.75, 1.5, 2.25, 3.0])

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 5.6),
                             gridspec_kw={"width_ratios": [1.25, 1]})

    ax = axes[0]
    cols = plt.cm.viridis(np.linspace(0.12, 0.88, len(times)))
    for (t, d), c in zip(times, cols):
        A2 = alpha_at(case, d)
        if A2 is None:
            continue
        outline(A2, p, ax, colors=[c], linewidths=2.0)
        ax.plot([], [], color=c, lw=2, label=f"t = {t:.2f}")
    ax.set_xlim(0, p["Lx"]); ax.set_ylim(0, p["Ly"])
    ax.set_aspect("equal"); ax.set_xlabel("x"); ax.set_ylabel("y")
    ax.set_title("(a) interface vs time, 160x320\n"
                 "the bubble flattens as it accelerates", fontsize=10.5)
    ax.legend(fontsize=8, loc="lower right")

    ax = axes[1]
    for name, c, lab in [("valid_n40", SLATE, "40x80"),
                         ("valid_n80", "#C9A66B", "80x160"),
                         ("valid_n160", NAVY, "160x320")]:
        cs = os.path.join(RUNS, name)
        if not os.path.isdir(cs):
            continue
        pp, _, _ = grid(cs)
        t, d = pick_times(cs, [3.0])[0]
        A2 = alpha_at(cs, d)
        if A2 is None:
            continue
        outline(A2, pp, ax, colors=[c], linewidths=2.0)
        ax.plot([], [], color=c, lw=2, label=lab)
    ax.set_aspect("equal")
    ax.set_xlim(0.15, 0.85); ax.set_ylim(0.75, 1.45)
    ax.set_xlabel("x"); ax.set_ylabel("y")
    ax.set_title("(b) mesh convergence of the shape at t = 3\n"
                 "outlines nearly coincide", fontsize=10.5)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    fig.suptitle("Hysing rising-bubble benchmark: interface evolution",
                 fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(os.path.join(ROOT, "fig5_shape_evolution.png"), dpi=160)
    print("wrote fig5_shape_evolution.png")


# ------------------------------------------------------- fig 6
def fig_gravity_fields():
    cases = [("grav_earth", "Earth  g = 9.81", 10.0),
             ("grav_mars", "Mars  g = 3.71", 3.78),
             ("grav_moon", "Moon  g = 1.62", 1.65)]
    cases = [c for c in cases if os.path.isdir(os.path.join(RUNS, c[0]))]
    if not cases:
        print("skip fig6: no gravity cases"); return
    want = [0.0, 2.5, 5.0, 8.0]

    fig, axes = plt.subplots(len(cases), len(want),
                             figsize=(2.15 * len(want), 4.0 * len(cases)))
    axes = np.atleast_2d(axes)

    for i, (key, lab, Eo) in enumerate(cases):
        case = os.path.join(RUNS, key)
        p, nx, ny = grid(case)
        x = (np.arange(nx) + 0.5) * p["Lx"] / nx
        y = (np.arange(ny) + 0.5) * p["Ly"] / ny
        for j, (t, d) in enumerate(pick_times(case, want)):
            ax = axes[i, j]
            A2 = alpha_at(case, d)
            if A2 is None:
                ax.axis("off"); continue
            ax.pcolormesh(x, y, A2, cmap=CM, vmin=0, vmax=1, shading="auto")
            ax.contour(x, y, A2, levels=[0.5], colors=["#111"], linewidths=0.9)
            ax.set_aspect("equal")
            ax.set_xticks([]); ax.set_yticks([])
            if i == 0:
                ax.set_title(f"t = {t:.1f}", fontsize=10)
            if j == 0:
                ax.set_ylabel(f"{lab}\nEo = {Eo:.2f}", fontsize=10)

    fig.suptitle("Same bubble, three gravities: lower Eotvos number means "
                 "slower rise and less deformation",
                 fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    fig.savefig(os.path.join(ROOT, "fig6_gravity_fields.png"), dpi=160)
    print("wrote fig6_gravity_fields.png")


# ------------------------------------------------------- fig 7
def fig_velocity():
    pairs = [("grav_earth", "Earth"), ("grav_mars", "Mars")]
    pairs = [p_ for p_ in pairs if os.path.isdir(os.path.join(RUNS, p_[0]))]
    if not pairs:
        print("skip fig7: no gravity cases"); return

    fig, axes = plt.subplots(1, len(pairs), figsize=(4.4 * len(pairs), 6.4))
    axes = np.atleast_1d(axes)

    vmax = 0.0
    store = []
    for key, lab in pairs:
        case = os.path.join(RUNS, key)
        p, nx, ny = grid(case)
        t, d = post.time_dirs(case)[-1]
        A2 = alpha_at(case, d)
        r = field(case, d, "U")
        if A2 is None or r is None or r[0] != "vector":
            store.append(None); continue
        U = r[1]
        mag = np.hypot(U[:, 0], U[:, 1]).reshape(ny, nx)
        vmax = max(vmax, np.percentile(mag, 99.5))
        store.append((p, nx, ny, A2, mag, t, lab))

    for ax, s in zip(axes, store):
        if s is None:
            ax.axis("off"); continue
        p, nx, ny, A2, mag, t, lab = s
        x = (np.arange(nx) + 0.5) * p["Lx"] / nx
        y = (np.arange(ny) + 0.5) * p["Ly"] / ny
        im = ax.pcolormesh(x, y, mag, cmap="magma", vmin=0, vmax=vmax,
                           shading="auto")
        ax.contour(x, y, A2, levels=[0.5], colors=["#8FE3FF"], linewidths=1.6)
        ax.set_aspect("equal"); ax.set_xticks([])
        ax.set_title(f"{lab}   t = {t:.1f}", fontsize=11)
        ax.set_ylabel("y")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.03,
                     label="|u|")

    fig.suptitle("Velocity magnitude with the interface overlaid\n"
                 "the Mars bubble drags a weaker wake",
                 fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(os.path.join(ROOT, "fig7_velocity.png"), dpi=160)
    print("wrote fig7_velocity.png")


if __name__ == "__main__":
    fig_shape_evolution()
    fig_gravity_fields()
    fig_velocity()
