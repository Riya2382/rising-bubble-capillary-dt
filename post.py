"""
post.py — extract the Hysing benchmark quantities from an OpenFOAM 13 case.

The three benchmark quantities defined by Hysing et al. (2009) are:

  centre of mass      y_c   = INT (1-alpha) y dV / INT (1-alpha) dV
  rise velocity       v     = INT (1-alpha) U_y dV / INT (1-alpha) dV
  circularity         circ  = (perimeter of the area-equivalent circle)
                              / (actual perimeter of the bubble)
                            = 2 sqrt(pi A) / P                (2D)

'1-alpha' is the gas (bubble) indicator because we assigned the heavy
surrounding fluid to phase 'water'.

The perimeter is obtained as P = INT |grad(alpha)| dV. For a diffuse volume
fraction that transitions 0->1 across a few cells this integral converges to
the interface length; it is the standard way to measure it from a VoF field
without reconstructing the interface. It is slightly resolution-dependent,
which is exactly why the mesh-convergence study exists.

Parsing: we read OpenFOAM's ASCII field files directly rather than using
functionObjects, so the same post-processor works unchanged for every case in
the UQ ensemble and there is no dependence on OpenFOAM version specifics.
The mesh is a single uniform block, so blockMesh's cell ordering
(x fastest, then y) lets us reshape the flat list to a 2D array.
"""

import os
import re
import numpy as np


def read_field(path):
    """Read an OpenFOAM ASCII volScalarField / volVectorField internalField."""
    with open(path, "r") as f:
        txt = f.read()

    m = re.search(r"internalField\s+uniform\s+([^;]+);", txt)
    if m:
        tok = m.group(1).strip()
        if tok.startswith("("):
            vals = [float(v) for v in tok.strip("()").split()]
            return ("uniform", np.array(vals))
        return ("uniform", float(tok))

    m = re.search(r"internalField\s+nonuniform\s+List<(\w+)>\s*\n?\s*(\d+)\s*\n?\s*\(",
                  txt)
    if not m:
        raise ValueError(f"cannot parse internalField in {path}")
    kind, n = m.group(1), int(m.group(2))
    start = m.end()
    depth = 1
    i = start
    while depth > 0:
        c = txt[i]
        if c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
        i += 1
    block = txt[start:i - 1]

    if kind == "scalar":
        arr = np.fromstring(block.replace("\n", " "), sep=" ")
        assert arr.size == n, f"{path}: expected {n} got {arr.size}"
        return ("scalar", arr)
    else:
        nums = np.fromstring(block.replace("(", " ").replace(")", " ")
                             .replace("\n", " "), sep=" ")
        arr = nums.reshape(n, 3)
        return ("vector", arr)


def perimeter_marching_squares(A2, dx, dy, level=0.5):
    """Interface length from the alpha = 0.5 contour, by marching squares.

    WHY NOT INT |grad alpha| dV (the first thing I tried):
      that estimator has a systematic bias whose size depends on how sharply
      the volume fraction is resolved. Calibrating it against the exact
      initial circle removes the bias at t = 0 but NOT later, because MULES
      interface compression sharpens the profile as the solution evolves.
      The result was circularity values ABOVE 1, which is impossible --
      the isoperimetric inequality bounds circularity by 1 for any shape.
      A diagnostic that can exceed its own theoretical maximum is not
      trustworthy, so it was replaced.

    This routine instead extracts the alpha = 0.5 iso-contour explicitly and
    measures the length of the resulting polyline. Corner values are the
    cell-centred alpha, so the contour is built on the (ny-1) x (nx-1) grid of
    squares spanned by cell centres. Crossings on each square edge are found
    by linear interpolation. Squares with two crossings give one segment;
    ambiguous saddle squares (four crossings) are resolved with the mean of
    the four corners, the standard disambiguation.

    Bounded by construction: it measures an actual polygon, so circularity
    computed from it cannot exceed 1 except by discretisation error of order
    the cell size.
    """
    ny, nx = A2.shape
    v00 = A2[:-1, :-1]
    v10 = A2[:-1, 1:]
    v11 = A2[1:, 1:]
    v01 = A2[1:, :-1]

    def cross(a, b, ax, ay, bx, by):
        """Interpolated crossing point between corners a and b (arrays)."""
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (level - a) / (b - a)
        t = np.clip(t, 0.0, 1.0)
        return ax + t * (bx - ax), ay + t * (by - ay)

    ix = np.arange(nx - 1) * dx
    iy = np.arange(ny - 1) * dy
    X, Y = np.meshgrid(ix, iy)

    # the four edges of each square: bottom, right, top, left
    edges = [
        (v00, v10, X, Y, X + dx, Y),
        (v10, v11, X + dx, Y, X + dx, Y + dy),
        (v11, v01, X + dx, Y + dy, X, Y + dy),
        (v01, v00, X, Y + dy, X, Y),
    ]

    has = []
    pts = []
    for a, b, ax, ay, bx, by in edges:
        h = ((a - level) * (b - level)) < 0
        px, py = cross(a, b, ax, ay, bx, by)
        has.append(h)
        pts.append((px, py))

    ncross = sum(h.astype(int) for h in has)
    total = 0.0

    # --- squares with exactly two crossings: one segment ---
    sel = ncross == 2
    if sel.any():
        idx = np.where(sel)
        P = []
        for h, (px, py) in zip(has, pts):
            m = h[idx]
            P.append((m, px[idx], py[idx]))
        xs = np.full((2, sel.sum()), np.nan)
        ys = np.full((2, sel.sum()), np.nan)
        slot = np.zeros(sel.sum(), dtype=int)
        for m, px, py in P:
            w = np.where(m)[0]
            xs[slot[w], w] = px[w]
            ys[slot[w], w] = py[w]
            slot[w] += 1
        total += np.nansum(np.hypot(xs[1] - xs[0], ys[1] - ys[0]))

    # --- saddle squares (four crossings): two segments ---
    sel4 = ncross == 4
    if sel4.any():
        idx = np.where(sel4)
        p = [(px[idx], py[idx]) for px, py in pts]      # b, r, t, l
        centre = 0.25 * (v00[idx] + v10[idx] + v11[idx] + v01[idx])
        conn_a = centre >= level                        # pairing choice
        # pairing A: (bottom-right)(top-left) ; pairing B: (bottom-left)(right-top)
        for k in range(len(centre)):
            b, r, t, l = [(p[j][0][k], p[j][1][k]) for j in range(4)]
            if conn_a[k]:
                segs = ((b, r), (t, l))
            else:
                segs = ((b, l), (r, t))
            for (x1, y1), (x2, y2) in segs:
                total += np.hypot(x2 - x1, y2 - y1)

    return total


def time_dirs(case):
    ts = []
    for d in os.listdir(case):
        try:
            t = float(d)
        except ValueError:
            continue
        if os.path.isdir(os.path.join(case, d)):
            ts.append((t, d))
    return sorted(ts)


def read_params(case):
    p = {}
    with open(os.path.join(case, "case_params.txt")) as f:
        for line in f:
            k, v = line.split("=")
            p[k.strip()] = float(v)
    return p


def analyse(case):
    """Return dict of time series for one case."""
    p = read_params(case)
    nx, ny = int(p["nx"]), int(p["ny"])
    Lx, Ly = p["Lx"], p["Ly"]
    dx, dy = Lx / nx, Ly / ny
    dV = dx * dy                       # per unit depth
    yc_cell = (np.arange(ny) + 0.5) * dy

    out = dict(t=[], area=[], yc=[], v=[], circ=[])
    for t, d in time_dirs(case):
        fa = os.path.join(case, d, "alpha.water")
        if not os.path.isfile(fa):
            continue
        kind, a = read_field(fa)
        if kind == "uniform":
            continue
        A2 = a.reshape(ny, nx)                 # [iy, ix]
        gas = 1.0 - A2

        area = gas.sum() * dV
        if area <= 0:
            continue
        yc = (gas.sum(axis=1) * yc_cell).sum() * dV / area

        # perimeter from the explicit alpha = 0.5 contour (bounded, unbiased)
        per = perimeter_marching_squares(A2, dx, dy)
        circ = 2.0 * np.sqrt(np.pi * area) / per if per > 0 else np.nan

        # rise velocity
        v = np.nan
        fu = os.path.join(case, d, "U")
        if os.path.isfile(fu):
            kindu, U = read_field(fu)
            if kindu == "vector":
                Uy = U[:, 1].reshape(ny, nx)
                v = (gas * Uy).sum() * dV / area

        out["t"].append(t)
        out["area"].append(area)
        out["yc"].append(yc)
        out["v"].append(v)
        out["circ"].append(circ)

    for k in out:
        out[k] = np.array(out[k])

    # No calibration factor is applied. The marching-squares perimeter is an
    # actual measured polygon length, so circularity is bounded by 1 by
    # construction; its value at t = 0 (where the exact answer is 1) is
    # reported as circ0 and serves as the accuracy check on the diagnostic.
    out["circ0"] = float(out["circ"][0]) if out["circ"].size else np.nan

    out["params"] = p
    return out


def summary(res, plateau_frac=0.25):
    """Scalar quantities of interest for the UQ study.

    v_term is the PLATEAU-AVERAGED rise velocity: the mean over the final
    `plateau_frac` of the time series. The first attempt used max(v), which
    turned out to be a bad quantity of interest -- at Mars and lunar gravity
    the bubble was still accelerating when the run stopped, so max(v) was
    simply "the velocity when I ran out of time", an artefact of endTime
    rather than a property of the physics. v_term is only meaningful if the
    run actually reached a plateau, so `v_drift` reports the relative change
    across the averaging window and should be small (< ~2%); it is the
    self-check that the QoI is well posed.
    """
    t, v, circ, yc, area = (res["t"], res["v"], res["circ"],
                            res["yc"], res["area"])
    ok = np.isfinite(v)
    tv, vv = t[ok], v[ok]
    out = dict(
        circ_min=float(np.nanmin(circ)),
        circ_end=float(circ[-1]),
        circ0=float(res.get("circ0", np.nan)),
        yc_end=float(yc[-1]),
        area_drift=float(abs(area[-1] - area[0]) / area[0]),
        t_end=float(t[-1]),
    )
    if vv.size >= 4:
        n = max(2, int(plateau_frac * vv.size))
        tail = vv[-n:]
        out["v_term"] = float(tail.mean())
        out["v_drift"] = float(abs(tail[-1] - tail[0]) / abs(tail.mean()))
        i = int(np.argmax(vv))
        out["v_max"] = float(vv[i])
        out["t_vmax"] = float(tv[i])
    else:
        out.update(v_term=np.nan, v_drift=np.nan, v_max=np.nan, t_vmax=np.nan)
    return out


if __name__ == "__main__":
    import sys
    for case in sys.argv[1:]:
        r = analyse(case)
        s = summary(r)
        print(f"{case}:")
        for k, val in s.items():
            print(f"   {k:12s} = {val:.6g}")
