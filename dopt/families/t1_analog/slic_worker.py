"""SLIC-convention simulation worker (PTM cards, Spectre-syntax netlists).

Runs under SLIC's own environment (slic-agent @ 6f26623, its ngspice and PTM
cards), never inside the SKY130 pipeline. It builds the full netlist exactly
as SLIC's evaluator does (circuitop.state_utils.construct_netlist_from_dataset:
the topology's netlist_gen testbench + the parameter values) and simulates it
with SLIC's NgspiceRunner.run_simulation, i.e. the same path as one
CircuitOpEnv step, without the agent-side action validation.

Protocol: one JSON object per stdin line
    {"id", "topology", "netlist", "params": {name: "10.5u", ...}, "tech_node": "65nm", "kind": null}
-> one JSON object per stdout line
    {"id", "ok", "metrics": {...}, "op_data": {...}, "seconds", "error"}

    SLIC_REPO=... python slic_worker.py
"""

import json
import math
import os
import sys
import time
import traceback
from pathlib import Path

REPO = Path(os.environ.get("SLIC_REPO", "/trace/scratch/biosimmlab/wxu2/dopt_bench/repo/slic-agent")).resolve()
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "circuit" / "data_pre"))
sys.path.insert(0, str(REPO / "agent_system" / "environments" / "env_package" / "circuitop"))
os.environ.setdefault("CIRCUITOP_TECH_NODE", "65nm")

from circuitop.state_utils import construct_netlist_from_dataset  # noqa: E402
from ngspice_runner import NgspiceRunner  # noqa: E402

KEYS = ("gain_dB", "differential_gain_db", "power", "bandwidth_MHz", "bandwidth_kind", "inband_flatness_db",
        "phase_margin_deg", "phase_margin_status", "offset_v", "cmrr_db", "psrr_plus_db", "psrr_minus_db",
        "valid", "error_type", "feedback")


def clean(v):
    if hasattr(v, "item"):
        v = v.item()
    if isinstance(v, float) and not math.isfinite(v):
        return None
    if isinstance(v, (int, float, str, bool)) or v is None:
        return v
    if isinstance(v, dict):
        return {str(k): clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [clean(x) for x in v]
    return str(v)


def main():
    scratch = Path(os.environ.get("SLIC_SCRATCH", "/tmp")) / ("slic_worker_%d" % os.getpid())
    scratch.mkdir(parents=True, exist_ok=True)
    runner = NgspiceRunner(scratch_dir=str(scratch))
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        req = json.loads(line)
        t0 = time.perf_counter()
        out = {"id": req.get("id"), "ok": False}
        try:
            os.environ["CIRCUITOP_TECH_NODE"] = req.get("tech_node") or "65nm"
            task = {"structure": {"netlist": req["netlist"]},
                    "metadata": {"topology_name": req["topology"]},
                    "initial_state": {"params": req["params"]}}
            if req.get("kind"):
                task["metadata"]["circuit_kind"] = req["kind"]
            netlist = construct_netlist_from_dataset(task, "netlist")
            res = runner.run_simulation(netlist_content=netlist, timeout=int(req.get("timeout", 300)), threads=1)
            m = {k: clean(v) for k, v in res.items()
                 if k != "op_data" and (isinstance(v, (int, float, str, bool)) or v is None or hasattr(v, "item"))}
            p = res.get("power")
            m["power_uW"] = None if p is None else float(p) * 1e6
            if m.get("gain_dB") is None:
                m["gain_dB"] = clean(res.get("gain", res.get("differential_gain_db")))
            out.update({"ok": True, "metrics": m, "op_data": clean(res.get("op_data", {}))})
        except Exception as e:  # reported, the caller decides
            out["error"] = "%s: %s" % (type(e).__name__, str(e).splitlines()[0] if str(e) else "")
            out["traceback"] = traceback.format_exc(limit=4)
        out["seconds"] = time.perf_counter() - t0
        sys.stdout.write(json.dumps(out) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
