#!/usr/bin/env bash
# Run from the SGLang repository root. Each variant starts its own D.
set -euo pipefail
: "${MODEL_PATH:?Set MODEL_PATH to the DeepSeek-V4-Flash-0731 checkpoint}"
runner="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/scoutindex_p1_g.py"
[[ -f "$runner" && -f python/sglang/launch_server.py ]] || {
    printf 'Run from the SGLang root and keep the two scripts together.\n' >&2
    exit 2
}
lab="${LAB:-/tmp/scoutindex-g}"
mkdir -p -- "$lab"
trial="$(mktemp -d "$lab/p1-G-XXXXXXXX")"
printf 'Stage G output %s\n' "$trial"
profiles=("${@}")
if (( ${#profiles[@]} == 0 )); then
    profiles=(p0 p1)
fi
extra=()
if [[ "${DRY_RUN:-0}" == 1 ]]; then
    extra+=(--dry-run)
fi
for variant in "${profiles[@]}"; do
    python "$runner" run G --variant "$variant" --out "$trial/$variant" \
        --cap 290 --bs 96 256 288 --ol 512 --seed 11000 --repeat 3 \
        --threads 20 --node-map 0,0,1,1 --trace scheduler "${extra[@]}"
done
if [[ "${DRY_RUN:-0}" == 1 ]]; then
    exit 0
fi
python - "$trial" "${profiles[@]}" <<'PY'
import csv
import sys
from pathlib import Path

root = Path(sys.argv[1])
variants = sys.argv[2:]
rows = []
for variant in variants:
    with (root / variant / "groups.csv").open(encoding="utf-8-sig") as stream:
        rows.extend(csv.DictReader(stream))
fields = ["variant", "target", "planned", "valid", "stable", "d_tok_s", "step_ms",
          "step_p95_ms", "tpot_mean_ms", "tpot_p95_ms", "throughput_delta_pct", "step_delta_ms"]
base = {r["target"]: r for r in rows if r["variant"] == "p0"}
def qualified(r):
    return r and r["planned"] == r["valid"] == r["stable"] and r.get("step_ms") and r.get("d_tok_s")
with (root / "comparison.csv").open("w", encoding="utf-8-sig", newline="") as stream:
    writer = csv.DictWriter(stream, fields, extrasaction="ignore")
    writer.writeheader()
    print("variant BS valid stable  D_tok/s step_ms TPOT_ms delta_pct")
    for r in rows:
        b = base.get(r["target"])
        if qualified(r) and qualified(b):
            r["throughput_delta_pct"] = round((float(r["d_tok_s"]) / float(b["d_tok_s"]) - 1)*100, 2)
            r["step_delta_ms"] = round(float(r["step_ms"]) - float(b["step_ms"]), 4)
        writer.writerow(r)
        print(*(r.get(k) or "-" for k in ("variant","target","valid","stable","d_tok_s","step_ms","tpot_mean_ms","throughput_delta_pct")))
print(root / "comparison.csv")
if not all(qualified(r) for r in rows):
    sys.exit("At least one batch has no qualified stable estimate. Inspect trials.csv.")
PY
