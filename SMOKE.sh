#!/usr/bin/env bash
# SMOKE.sh — 2-minute end-to-end check before committing to the long run.
# Generates one tiny case, meshes it, solves 0.2 s, post-processes it.
# Everything it prints also goes to smoke_log.txt for Claude to read.

cd "$(dirname "$0")" || exit 1
LOG="smoke_log.txt"
: > "$LOG"
exec > >(tee -a "$LOG") 2>&1

echo "=== python packages ==="
python3 - <<'PY'
import sys
print("python", sys.version.split()[0])
for m in ["numpy", "scipy", "matplotlib"]:
    try:
        mod = __import__(m)
        print(f"  {m:12s} OK  {getattr(mod,'__version__','?')}")
    except ImportError:
        print(f"  {m:12s} MISSING  <-- required")
PY

echo
echo "=== OpenFOAM ==="
echo "WM_PROJECT_VERSION = $WM_PROJECT_VERSION"
which blockMesh foamRun || { echo "FATAL: OpenFOAM not in PATH"; exit 1; }

# OpenFOAM refuses any case path containing a space, and this script lives in
# "F:\Martian Mindset\..." -- so all cases run under $HOME (also much faster,
# native ext4 rather than the 9p-mounted Windows drive).
WORK="$HOME/martian_of"
mkdir -p "$WORK"
echo
echo "=== work dir: $WORK ==="

echo
echo "=== generating tiny case ==="
rm -rf "$WORK/smoke_case"
python3 - "$WORK" <<'PY'
import sys, os
from make_case import write_case, dimensionless
p = write_case(os.path.join(sys.argv[1], "smoke_case"),
               nx=20, ny=40, endTime=0.2, writeInterval=0.05)
print("generated smoke_case")
for k, v in dimensionless(p).items():
    print(f"   {k} = {v:.4f}")
PY
[ -d "$WORK/smoke_case" ] || { echo "FATAL: case generation failed"; exit 1; }

echo
echo "=== blockMesh ==="
( cd "$WORK/smoke_case" && blockMesh 2>&1 | tail -25 )
if [ ! -f "$WORK/smoke_case/constant/polyMesh/points" ]; then
    echo "FATAL: blockMesh produced no mesh"
    exit 1
fi

echo
echo "=== foamRun (0.2 s) ==="
( cd "$WORK/smoke_case" && foamRun 2>&1 | tail -40 )

echo
echo "=== time directories ==="
ls -d "$WORK"/smoke_case/[0-9]* 2>/dev/null

echo
echo "=== post-processing ==="
python3 - "$WORK" <<'PY'
import sys, os
import post
try:
    r = post.analyse(os.path.join(sys.argv[1], "smoke_case"))
    print("times:", r["t"])
    print("area :", r["area"])
    print("yc   :", r["yc"])
    print("circ :", r["circ"])
    print("v    :", r["v"])
    print()
    print("SUMMARY:", post.summary(r))
    print()
    if len(r["t"]) > 1:
        print("SMOKE TEST PASSED")
    else:
        print("SMOKE TEST INCOMPLETE: only one time level written")
except Exception as e:
    import traceback; traceback.print_exc()
    print("SMOKE TEST FAILED in post-processing")
PY

echo
echo "wrote $LOG  --  tell Claude the smoke test is done"
