#!/usr/bin/env bash
# End-to-end test of the visibility experiment on synthetic slides (a few minutes, 2 CPUs).
# Needs snakemake and the packages of envs/visibility.yml in the current environment.
#   bash tests/run_tests.sh [work folder]
set -euo pipefail
cd "$(dirname "$0")/.."
WORK=${1:-$(mktemp -d)}
echo "work folder: $WORK"
for mode in hidden nonlinear; do
    python tests/make_synthetic.py --out "$WORK/$mode/results_v074" --state "$mode"
    snakemake --profile profiles/local --config results_dir="$WORK/$mode/results_v074" out_dir="$WORK/$mode/run" \
        > "$WORK/$mode/snakemake.log" 2>&1
done
python - "$WORK" <<'EOF'
import json, sys
from pathlib import Path
work = Path(sys.argv[1])
ok = True
for mode in ("hidden", "nonlinear"):
    run = work / mode / "run"
    for f in sorted((run / "within").glob("*.info.json")):
        d = json.loads(f.read_text())["checks"]["baseline_r2_max_abs_difference"]
        good = d is not None and d < 1e-4
        ok &= good
        print(f"{mode} {f.name}: baseline reproduces the pipeline (max |dR2| {d:.1g})", "OK" if good else "FAIL")
    text = (run / "summary" / "visibility_verdict.txt").read_text()
    lig = text.split("ligand vs other: ")[1].split("\n")[0]
    mac = text.split("macrophage state vs identity: ")[1].split("\n")[0]
    want_mac = "HOLDS" if mode == "hidden" else "CLOSES"
    good = mac.startswith(want_mac) and lig.startswith("HOLDS")
    ok &= good
    print(f"{mode}: ligand {lig}, macrophage {mac} (expected HOLDS, {want_mac})", "OK" if good else "FAIL")
    if mode == "hidden":  # genes without signal must not look as if they learn from a second slide
        lc = text.split("Learning curve")[1].split("macrophage state vs identity: ")[1].split("\n")[0]
        good = "gain MORE" not in lc
        ok &= good
        print(f"hidden: learning curve, macrophage state: {lc[:70]}...", "OK" if good else "FAIL")
print("ALL TESTS PASSED" if ok else "SOME TESTS FAILED")
sys.exit(0 if ok else 1)
EOF
