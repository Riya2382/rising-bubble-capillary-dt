"""
driver.py — builds, runs and post-processes every case in the study.

Stages (each is skippable / resumable; results are cached as .json so an
interrupted overnight run can simply be restarted):

  1. validation  : Hysing Case 1 at three mesh levels -> benchmark comparison
                   and mesh convergence
  2. gravity     : the same bubble at Earth / Mars / Moon gravity
  3. uq          : Latin-Hypercube ensemble at Mars gravity over
                   (sigma, mu1, R0) -> GP surrogate -> distribution + Sobol

Cases run in parallel across cores (each OpenFOAM case is serial; we simply
run several at once, which is the right granularity for an ensemble).

Usage:
    python3 driver.py validation
    python3 driver.py gravity
    python3 driver.py uq
    python3 driver.py all
"""

import json
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from make_case import write_case, dimensionless
import post

ROOT = os.path.dirname(os.path.abspath(__file__))

# ---------------------------------------------------------------------------
# IMPORTANT: OpenFOAM rejects any case path containing a space
# (fileName::stripInvalid silently deletes the space and then fails).
# The scripts live in "F:\Martian Mindset\..." which has one, so all cases are
# run under $HOME instead. That is also the native Linux filesystem rather than
# the 9p-mounted Windows drive, which is several times faster for OpenFOAM's
# many small ASCII files. Results are copied back to the mounted folder.
# ---------------------------------------------------------------------------
WORK = os.path.expanduser("~/martian_of")
RUNS = os.path.join(WORK, "runs")
RESULTS = os.path.join(WORK, "results")
MIRROR = os.path.join(ROOT, "results")     # copy of results next to scripts
for d in (WORK, RUNS, RESULTS, MIRROR):
    os.makedirs(d, exist_ok=True)


def save(name, obj):
    """Write results to the work dir and mirror them next to the scripts."""
    for d in (RESULTS, MIRROR):
        with open(os.path.join(d, name), "w") as f:
            json.dump(obj, f, indent=2)

G_EARTH = 0.98                      # benchmark gravity == "Earth"
F_MARS, F_MOON = 3.71 / 9.81, 1.62 / 9.81

# how many cases to run at once (each case is single-core)
NPAR = max(1, min(6, os.cpu_count() - 2))


def run_case(name, params, force=False):
    """Generate + run one OpenFOAM case. Returns (name, summary dict)."""
    case = os.path.join(RUNS, name)
    done = os.path.join(case, ".DONE")
    if os.path.exists(done) and not force:
        try:
            return name, post.summary(post.analyse(case))
        except Exception:
            pass

    if os.path.exists(case):
        subprocess.run(["rm", "-rf", case])
    write_case(case, **params)

    log = open(os.path.join(case, "run.log"), "w")
    t0 = time.time()
    try:
        subprocess.run(["blockMesh"], cwd=case, stdout=log, stderr=log,
                       check=True)
        subprocess.run(["foamRun"], cwd=case, stdout=log, stderr=log,
                       check=True)
    except subprocess.CalledProcessError as e:
        log.close()
        return name, {"error": f"solver failed ({e}); see run.log"}
    log.close()

    with open(done, "w") as f:
        f.write(f"wall={time.time()-t0:.1f}s\n")

    try:
        s = post.summary(post.analyse(case))
        s["wall"] = time.time() - t0
        return name, s
    except Exception as e:
        return name, {"error": f"post-processing failed: {e}"}


def _run_star(a):
    return run_case(*a)


def parallel(jobs):
    out = {}
    print(f"running {len(jobs)} cases, {NPAR} at a time ...", flush=True)
    with ProcessPoolExecutor(max_workers=NPAR) as ex:
        for i, (name, s) in enumerate(ex.map(_run_star, jobs), 1):
            out[name] = s
            tag = s.get("error", f"v_max={s.get('v_max', float('nan')):.4f} "
                                 f"circ_min={s.get('circ_min', float('nan')):.4f}")
            print(f"  [{i}/{len(jobs)}] {name}: {tag}", flush=True)
    return out


# ---------------------------------------------------------------- stages
def stage_validation():
    jobs = []
    for n in (40, 80, 160):
        jobs.append((f"valid_n{n}", dict(nx=n, ny=2 * n, endTime=3.0), False))
    res = parallel(jobs)
    save("validation.json", res)
    return res


# The gravity study uses a TALLER domain than the benchmark (Ly = 4 instead
# of 2) and a longer end time. Reason: at Mars and lunar gravity the bubble
# accelerates far more slowly, and in the benchmark box it had not reached a
# terminal velocity by t = 3 -- so the measured "velocity" was an artefact of
# where the simulation stopped. Channel WIDTH is kept at 1 so the wall
# confinement (d/W = 0.5) is identical across the three gravities and does not
# contaminate the comparison.
def stage_gravity():
    jobs = []
    for label, f in (("earth", 1.0), ("mars", F_MARS), ("moon", F_MOON)):
        jobs.append((f"grav_{label}",
                     dict(nx=80, ny=320, Ly=4.0, g=G_EARTH * f,
                          endTime=8.0, writeInterval=0.1), False))
    res = parallel(jobs)
    save("gravity.json", res)
    return res


def lhs(n, d, seed=12345):
    rng = np.random.default_rng(seed)
    u = (np.arange(n)[:, None] + rng.random((n, d))) / n
    for j in range(d):
        rng.shuffle(u[:, j])
    return u


# uncertain inputs at MARS gravity.
#   sigma : surface tension     +-20%  (contamination, dissolved species)
#   mu1   : liquid viscosity    +-20%  (temperature dependence)
#   R0    : bubble release size +-20%  (poorly characterised nucleation)
# gravity is NOT uncertain: Mars g is known precisely, it is a *condition*.
UQ_BOUNDS = np.array([[19.6, 29.4],      # sigma
                      [8.0, 12.0],       # mu1
                      [0.20, 0.30]])     # R0
UQ_NAMES = ["sigma", "mu1", "R0"]
N_UQ = 30


def _uq_params(s, m, r, nx):
    return dict(nx=nx, ny=4 * nx, Ly=4.0,
                g=G_EARTH * F_MARS,
                sigma=float(s), mu1=float(m), R0=float(r),
                endTime=8.0, writeInterval=0.1)


def stage_uq():
    U = lhs(N_UQ, 3)
    X = UQ_BOUNDS[:, 0] + U * (UQ_BOUNDS[:, 1] - UQ_BOUNDS[:, 0])
    jobs = [(f"uq_{i:03d}", _uq_params(s, m, r, 40), False)
            for i, (s, m, r) in enumerate(X)]
    res = parallel(jobs)
    out = {"U": U.tolist(), "X": X.tolist(), "names": UQ_NAMES,
           "bounds": UQ_BOUNDS.tolist(), "runs": res}
    save("uq.json", out)
    return out


# A UQ result is only worth reporting if its CONCLUSIONS survive a change of
# numerical fidelity. The ensemble is run on a coarse mesh for cost; this stage
# repeats a subset at 2x resolution so we can check whether the surrogate and
# the sensitivity ranking are artefacts of the coarse grid. Without this the
# honest answer to "would your Sobol indices change on a finer mesh?" is
# "I don't know".
N_FID = 8


def stage_fidelity():
    U = lhs(N_UQ, 3)
    X = UQ_BOUNDS[:, 0] + U * (UQ_BOUNDS[:, 1] - UQ_BOUNDS[:, 0])
    idx = np.linspace(0, N_UQ - 1, N_FID).astype(int)
    jobs = [(f"fid_{i:03d}", _uq_params(*X[i], 80), False) for i in idx]
    res = parallel(jobs)
    save("fidelity.json", {"idx": idx.tolist(), "runs": res})
    return res


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    t0 = time.time()
    if what in ("validation", "all"):
        print("\n=== STAGE 1: validation / mesh convergence ===")
        stage_validation()
    if what in ("gravity", "all"):
        print("\n=== STAGE 2: gravity sweep ===")
        stage_gravity()
    if what in ("uq", "all"):
        print("\n=== STAGE 3: UQ ensemble (30 runs, nx=40) ===")
        stage_uq()
    if what in ("fidelity", "all"):
        print("\n=== STAGE 4: fidelity check (8 runs, nx=80) ===")
        stage_fidelity()
    print(f"\ntotal wall time: {(time.time()-t0)/60:.1f} min")
