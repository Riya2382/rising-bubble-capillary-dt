"""
rerun_v2.py -- re-run the whole original study with the time step capped at
half the Brackbill capillary limit, WITHOUT touching the original results.

Why: diag.py showed the original runs exceeded the capillary time-step limit
(3.8x at 80x160, 10.7x at 160x320), which is what made peak rise velocity
drift away from Hysing with refinement. The gravity sweep, UQ ensemble and
fidelity check used the same settings, so their numbers inherit the error.

What it does: reuses driver.py and analyse.py unchanged, but
  - injects maxDeltaT = 0.5 * capillary_dt(nx, rho2, sigma) into every case
    (sigma varies across the UQ ensemble, so the cap is computed per case)
  - writes cases to ~/martian_of_v2/runs (original ~/martian_of untouched)
  - writes results to results_v2/ and figures + RESULTS.txt to v2/

Usage (WSL, OpenFOAM 13 sourced):
    nohup python3 rerun_v2.py run all > v2_log.txt 2>&1 &    # ~3-4 h
    python3 rerun_v2.py run gravity                          # one stage
    python3 rerun_v2.py analyse                              # figures
"""
import math
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.expanduser("~/martian_of_v2")
RUNS = os.path.join(WORK, "runs")
RESULTS = os.path.join(WORK, "results")
MIRROR = os.path.join(ROOT, "results_v2")
OUTDIR = os.path.join(ROOT, "v2")
for d in (RUNS, RESULTS, MIRROR, OUTDIR):
    os.makedirs(d, exist_ok=True)


def capillary_dt(nx, Lx, rho1, rho2, sigma):
    """Brackbill et al. (1992): dt <= sqrt((rho1 + rho2) dx^3 / (4 pi sigma))."""
    dx = Lx / nx
    return math.sqrt((rho1 + rho2) * dx ** 3 / (4 * math.pi * sigma))


def run(stage):
    import driver
    import make_case
    from make_case import DEFAULTS

    orig_write = make_case.write_case

    def write_case_capped(path, **kw):
        p = dict(DEFAULTS)
        p.update(kw)
        cap = 0.5 * capillary_dt(p["nx"], p["Lx"], p["rho1"], p["rho2"], p["sigma"])
        kw["maxDeltaT"] = min(p["maxDeltaT"], cap)
        return orig_write(path, **kw)

    driver.write_case = write_case_capped
    driver.WORK, driver.RUNS = WORK, RUNS
    driver.RESULTS, driver.MIRROR = RESULTS, MIRROR

    stages = {"validation": driver.stage_validation,
              "gravity": driver.stage_gravity,
              "uq": driver.stage_uq,
              "fidelity": driver.stage_fidelity}
    todo = list(stages) if stage == "all" else [stage]
    for s in todo:
        print(f"\n=== v2 stage: {s} (dt capped at 0.5 x capillary limit) ===",
              flush=True)
        stages[s]()


def analyse():
    import analyse as A
    A.RUNS, A.RES, A.ROOT = RUNS, MIRROR, OUTDIR
    A.fig_validation()
    A.fig_gravity()
    pack = A.fig_uq()
    A.fig_fidelity(pack)
    with open(os.path.join(OUTDIR, "RESULTS.txt"), "w") as fh:
        fh.write("\n".join(A.OUT) + "\n")
    print(f"wrote figures and RESULTS.txt to {OUTDIR}")


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in ("run", "analyse"):
        sys.exit(__doc__)
    if sys.argv[1] == "run":
        run(sys.argv[2] if len(sys.argv) > 2 else "all")
    else:
        analyse()
