#!/bin/bash
# Login node, once: inputs of the one-GPU chain check (orchard_chain_check.sh). Reads dopt_b1/ and copies only.
set -euo pipefail
W=/project/community/wxu2
CH=$W/envkit_chain
SRC=$W/dopt_b1
mkdir -p $CH/logs
# 1. a copy of the B1 package as it is now (never edited in place)
rm -rf $CH/impl.tmp && mkdir -p $CH/impl.tmp
( cd $SRC/impl && tar --exclude=__pycache__ -cf - . ) | ( cd $CH/impl.tmp && tar -xf - )
rm -rf $CH/impl && mv $CH/impl.tmp $CH/impl
( cd $SRC/impl && find . -type f -not -path '*__pycache__*' -exec md5sum {} + | sort -k2 ) > $CH/impl_source.md5
# 2. a small pool: per family the two 'initial' prefixes with the shortest prompts, with their episode logs
python3 - "$SRC/pool_v1" "$CH/pool_chain" <<'PY'
import json, os, shutil, sys
src, out = sys.argv[1], sys.argv[2]
rows = [json.loads(l) for l in open(os.path.join(src, "pool.jsonl")) if l.strip()]
pick = []
for fam in sorted({r["family"] for r in rows}):
    rr = sorted([r for r in rows if r["family"] == fam and r["source"] == "initial"], key=lambda r: r["prompt_len"])
    pick += rr[:2]
shutil.rmtree(out, ignore_errors=True)
os.makedirs(os.path.join(out, "episodes"))
for r in pick:
    shutil.copy2(os.path.join(src, r["log"]), os.path.join(out, r["log"]))
for f in ("family_units.json", "pool_report.json"):
    if os.path.exists(os.path.join(src, f)):
        shutil.copy2(os.path.join(src, f), os.path.join(out, f))
with open(os.path.join(out, "pool.jsonl"), "w", newline="\n") as f:
    for r in pick:
        f.write(json.dumps(r) + "\n")
print("pool_chain:", len(pick), "prefixes:", [(r["family"], r["prompt_len"]) for r in pick])
PY
# 3. downloader (huggingface_hub in a throwaway venv; nothing under envs/ is used)
if [ ! -x $CH/dlvenv/bin/hf ]; then
  python3 -m venv $CH/dlvenv && $CH/dlvenv/bin/pip -q install -U pip 'huggingface_hub[hf_xet]'
fi
echo "setup done $(date '+%F %T')"
