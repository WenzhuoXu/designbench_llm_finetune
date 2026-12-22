"""Write the drc skip markers for the Orchard roots (cbd1 Stream 1 split, coordinator 12-21).
usage: python write_markers.py drc_markers.json /storage/wxu/cbd1/s1/roots
Each Orchard root gets <roots>/<root_id>/DONE.json (new directory, temp name + rename), which drc's run_root reads and
returns at once. A root whose directory already exists (drc has started it) aborts the whole call before anything is
written."""
import json
import os
import sys

mk = json.load(open(sys.argv[1]))
base = sys.argv[2]
seen = [r for r in mk if os.path.exists(os.path.join(base, r))]
if seen:
    sys.exit(f"ABORT: drc already has {seen}")
for r, d in mk.items():
    rd = os.path.join(base, r)
    os.makedirs(rd)
    tmp = os.path.join(rd, ".DONE.json.tmp")
    json.dump(d, open(tmp, "w"), indent=1)
    os.rename(tmp, os.path.join(rd, "DONE.json"))
print("markers written:", len(mk))
