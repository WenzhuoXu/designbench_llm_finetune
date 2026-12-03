"""Write a reduced tt-corner model library next to sky130.lib.spice that loads
only the devices AnalogGym's netlists use (1.8 V nfet/pfet incl. lvt, MIM cap,
high-po resistor). The model cards themselves are the PDK's own files, untouched;
only device types no topology instantiates are left out, which cuts ngspice's
parse time per call.

    python -m dopt.families.t1_analog.trim_models [PDK_ROOT]
"""

from __future__ import annotations

import os
import re
import sys

KEEP = re.compile(r"sky130_fd_pr__(nfet_01v8|pfet_01v8|nfet_01v8_lvt|pfet_01v8_lvt)__")
LIB_NAME = "dopt_tt.lib.spice"


def main(pdk: str) -> str:
    ng = os.path.join(pdk, "sky130A", "libs.tech", "ngspice")
    src = os.path.join(ng, "corners", "tt.spice")
    out_c = os.path.join(ng, "corners", "dopt_tt.spice")
    lines = []
    for line in open(src):
        s = line.strip()
        if s.lower().startswith(".include") and "libs.ref" in s and not KEEP.search(s):
            continue
        lines.append(line)
    with open(out_c, "w") as fh:
        fh.write("* dopt: corners/tt.spice restricted to 1.8 V nfet/pfet (+lvt)\n")
        fh.writelines(lines)
    lib = os.path.join(ng, LIB_NAME)
    with open(lib, "w") as fh:
        fh.write("* dopt reduced tt library (see dopt/families/t1_analog/trim_models.py)\n"
                 ".param mc_mm_switch=0\n.param mc_pr_switch=0\n"
                 '.include "corners/dopt_tt.spice"\n'
                 '.include "r+c/res_typical__cap_typical.spice"\n'
                 '.include "r+c/res_typical__cap_typical__lin.spice"\n')
    return lib


if __name__ == "__main__":
    print(main(sys.argv[1] if len(sys.argv) > 1 else "/trace/home/wxu2/dopt/data/pdk"))
