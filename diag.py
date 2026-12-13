"""
diag.py -- Week 1: why does peak rise velocity move AWAY from Hysing with
mesh refinement?

Three hypotheses, one variable changed at a time, each at two meshes so we
see the TREND with refinement, not just a single number:

  base   : original settings (interfaceCompression, maxCo 0.5), finer output
  co01   : time step 5x smaller   (maxCo = maxAlphaCo = 0.1)
  mplic  : geometric VoF advection (div(phi,alpha) Gauss MPLIC)

Reading the result:
  - co01 fixes it  -> temporal error (Euler + large Co) was the cause
  - mplic fixes it -> algebraic interface compression was the cause
  - neither        -> look at surface-tension / curvature next (step 2)

Does NOT touch the original study: cases go to ~/martian_of/diag/,
results to results/diag.json (new file). make_case.py is imported, not edited.

Usage (inside WSL, OpenFOAM 13 sourced):
    python3 diag.py                 # set 1: base / co01 / mplic
    python3 diag.py --set=cap       # set 2: capillary-limited time step
    python3 diag.py --set=t80       # set 3: temporal / coupling checks at 80x160
    python3 diag.py --set=fine      # set 4: 320x640, overnight
    python3 diag.py --set=case2     # set 5: Hysing Case 2, 80x160 and 160x320
    python3 diag.py [--set=cap] --report   # reprint a saved table
    python3 diag.py --set=fine --post-only # table from a hand-resumed run
"""
import json, os, re, shutil, subprocess, sys, time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from make_case import write_case
import post

ROOT = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.expanduser("~/martian_of/diag")
OUT = os.path.join(ROOT, "results", "diag.json")
os.makedirs(WORK, exist_ok=True)

# Hysing et al. (2009) reference values (finest grids; Case 1 = mean of the
# three codes, as analyse.py uses; Case 2 = TP2D at 1/h = 640, the only code
# that converged through the break-up phase -- the others disagree on circ_min)
REF = dict(circ_min=0.9012, v_max=0.2419, yc_end=1.0808, v_max2=float("nan"))
REF_CASE2 = dict(circ_min=0.5869, v_max=0.2524, yc_end=1.1380, v_max2=0.2434)

import math


def capillary_dt(n, rho1=1000.0, rho2=100.0, sigma=24.5, Lx=1.0):
    """Brackbill (1992) capillary-wave time-step limit for explicit CSF:
    dt <= sqrt((rho1 + rho2) dx^3 / (4 pi sigma)). It scales as dx^1.5,
    faster than the CFL limit (dx^1), so a run that is CFL-limited on a
    coarse mesh violates it more and more as the mesh is refined."""
    dx = Lx / n
    return math.sqrt((rho1 + rho2) * dx ** 3 / (4 * math.pi * sigma))


# Hysing Case 2: rho2 = 1, mu2 = 0.1, sigma = 1.96 (Re 35, Eo 125)
CASE2 = dict(rho2=1.0, mu2=0.1, sigma=1.96)

VARIANT_SETS = {
    # set 1: the first diagnosis (maxCo and advection scheme)
    "1": {
        "base":  dict(params=lambda n: {},                              mplic=False),
        "co01":  dict(params=lambda n: dict(maxCo=0.1, maxAlphaCo=0.1), mplic=False),
        "mplic": dict(params=lambda n: {},                              mplic=True),
    },
    # set 2: respect the capillary limit (dt <= 0.5 x Brackbill)
    "cap": {
        "cap":       dict(params=lambda n: dict(maxDeltaT=0.5 * capillary_dt(n)),
                          mplic=False),
        "cap_mplic": dict(params=lambda n: dict(maxDeltaT=0.5 * capillary_dt(n)),
                          mplic=True),
    },
    # set 3: is the remaining ~2% offset temporal / coupling? (cheap, 80x160)
    "t80": {
        "cap25":   dict(params=lambda n: dict(maxDeltaT=0.25 * capillary_dt(n)),
                        mplic=True),
        "outer3":  dict(params=lambda n: dict(maxDeltaT=0.5 * capillary_dt(n)),
                        mplic=True,
                        edits=[(r"nOuterCorrectors\s+\d+;", "nOuterCorrectors    3;",
                                "fvSolution")]),
        "cn09":    dict(params=lambda n: dict(maxDeltaT=0.5 * capillary_dt(n)),
                        mplic=True,
                        edits=[(r"default\s+Euler;", "default         CrankNicolson 0.9;",
                                "fvSchemes")]),
    },
    # set 5: Hysing Case 2 (density ratio 1000, Eo 125), capillary-limited dt
    "case2": {
        "c2_comp":  dict(params=lambda n: dict(CASE2, maxDeltaT=0.5 * capillary_dt(
                             n, rho2=CASE2["rho2"], sigma=CASE2["sigma"])), mplic=False),
        "c2_mplic": dict(params=lambda n: dict(CASE2, maxDeltaT=0.5 * capillary_dt(
                             n, rho2=CASE2["rho2"], sigma=CASE2["sigma"])), mplic=True),
    },
    # set 4: one finer mesh, overnight: does the offset close with refinement?
    "fine": {
        "cap_mplic": dict(params=lambda n: dict(maxDeltaT=0.5 * capillary_dt(n)),
                          mplic=True),
    },
}
SET_MESHES = {"1": (80, 160), "cap": (80, 160), "t80": (80,), "fine": (320,),
              "case2": (80, 160)}
SET = "1"
for a in sys.argv[1:]:
    if a.startswith("--set="):
        SET = a.split("=", 1)[1]
VARIANTS = VARIANT_SETS[SET]
POST_ONLY = "--post-only" in sys.argv
MESHES = SET_MESHES[SET]
if SET == "case2":
    REF = REF_CASE2
if SET != "1":
    OUT = OUT.replace("diag.json", f"diag_{SET}.json")
KEEP_TIMES = {"0", "1", "2", "3"}       # full fields kept after post-processing


def build(name, variant, n):
    case = os.path.join(WORK, name)
    if os.path.exists(case):
        shutil.rmtree(case)
    p = dict(nx=n, ny=2 * n, endTime=3.0, writeInterval=0.02)
    p.update(VARIANTS[variant]["params"](n))
    write_case(case, **p)
    if VARIANTS[variant]["mplic"]:
        f = os.path.join(case, "system", "fvSchemes")
        txt = open(f).read()
        new, k = re.subn(r"div\(phi,alpha\)\s+[^;]+;",
                         "div(phi,alpha)  Gauss MPLIC;", txt)
        assert k == 1, "could not find div(phi,alpha) line"
        open(f, "w").write(new)
    for pat, rep, fname in VARIANTS[variant].get("edits", []):
        f = os.path.join(case, "system", fname)
        txt = open(f).read()
        new, k = re.subn(pat, rep, txt)
        assert k == 1, f"edit {pat!r} matched {k} times in {fname}"
        open(f, "w").write(new)
    return case


def run(job):
    name, variant, n = job
    case = os.path.join(WORK, name)
    if POST_ONLY:
        # post-process a case that was run (or resumed) by hand; never rebuild,
        # and always re-read the fields (ignore any earlier cache)
        if not os.path.isdir(case):
            return name, {"error": f"{case} does not exist"}
        res = post.analyse(case)
        open(os.path.join(case, ".DONE"), "w").write("wall=nan\n")
        series = {k: res[k].tolist() for k in ("t", "v", "circ", "yc", "area")}
        series["circ0"] = res["circ0"]
        json.dump(series, open(os.path.join(case, "series.json"), "w"))
    elif os.path.exists(os.path.join(case, ".DONE")):
        # cached: intermediate fields were deleted, so use the saved series
        res = {k: np.array(v) for k, v in
               json.load(open(os.path.join(case, "series.json"))).items()}
    else:
        case = build(name, variant, n)
        t0 = time.time()
        with open(os.path.join(case, "run.log"), "w") as log:
            try:
                subprocess.run(["blockMesh"], cwd=case, stdout=log,
                               stderr=log, check=True)
                subprocess.run(["foamRun"], cwd=case, stdout=log,
                               stderr=log, check=True)
            except subprocess.CalledProcessError as e:
                return name, {"error": f"{e}; see {case}/run.log"}
        res = post.analyse(case)
        open(os.path.join(case, ".DONE"), "w").write(
            f"wall={time.time() - t0:.0f}\n")
        # save the time series, then drop bulky intermediate fields
        series = {k: res[k].tolist() for k in ("t", "v", "circ", "yc", "area")}
        series["circ0"] = res["circ0"]
        json.dump(series,
                  open(os.path.join(case, "series.json"), "w"))
        for d in os.listdir(case):
            try:
                float(d)
            except ValueError:
                continue
            if d not in KEEP_TIMES:
                shutil.rmtree(os.path.join(case, d))
    s = post.summary(res)
    t, v = np.asarray(res["t"]), np.asarray(res["v"])
    late = (t >= 1.5) & np.isfinite(v)
    s["v_max2"] = float(v[late].max()) if late.any() else float("nan")
    s["wall"] = float(open(os.path.join(case, ".DONE")).read().split("=")[1])
    return name, s


def report(res):
    print(f"\n{'case':>12} {'v_max':>8} {'dev%':>7} {'t_vmax':>6} "
          f"{'circ_min':>9} {'dev%':>7} {'yc(3)':>7} {'dev%':>7} {'v_max2':>7} {'dArea':>8} {'wall':>6}")
    for v in VARIANTS:
        for n in MESHES:
            name = f"{v}_n{n}"
            s = res.get(name)
            if s is None or "error" in s:
                print(f"{name:>12}  {s and s.get('error', 'missing')}")
                continue
            d = lambda k: 100 * (s[k] - REF[k]) / REF[k]
            print(f"{name:>12} {s['v_max']:8.4f} {d('v_max'):+7.2f} {s['t_vmax']:6.2f} "
                  f"{s['circ_min']:9.4f} {d('circ_min'):+7.2f} {s['yc_end']:7.4f} "
                  f"{d('yc_end'):+7.2f} {s.get('v_max2', float('nan')):7.4f} "
                  f"{s['area_drift']:8.1e} {s['wall']:6.0f}")
    print(f"{'Hysing':>12} {REF['v_max']:8.4f} {'':>7} {'':>6} "
          f"{REF['circ_min']:9.4f} {'':>7} {REF['yc_end']:7.4f} {'':>7} {REF['v_max2']:7.4f}")
    print("\nThe question is the SIGN of the trend 80 -> 160 for each variant:"
          "\nmoving toward the reference = converging; away = the bug is still there.")


if __name__ == "__main__":
    if "--report" in sys.argv:
        report(json.load(open(OUT)))
        sys.exit()
    if shutil.which("foamRun") is None and not POST_ONLY:
        sys.exit("FATAL: OpenFOAM not loaded in this shell (source its bashrc).")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    jobs = [(f"{v}_n{n}", v, n) for v in VARIANTS for n in MESHES]
    npar = max(1, min(len(jobs), (os.cpu_count() or 2) - 1))
    print(f"{len(jobs)} cases, {npar} at a time, in {WORK}", flush=True)
    res = {}
    with ProcessPoolExecutor(max_workers=npar) as ex:
        for i, (name, s) in enumerate(ex.map(run, jobs), 1):
            res[name] = s
            print(f"  [{i}/{len(jobs)}] {name}: "
                  f"{s.get('error') or 'v_max=%.4f' % s['v_max']}", flush=True)
            json.dump(res, open(OUT, "w"), indent=2)
    report(res)
