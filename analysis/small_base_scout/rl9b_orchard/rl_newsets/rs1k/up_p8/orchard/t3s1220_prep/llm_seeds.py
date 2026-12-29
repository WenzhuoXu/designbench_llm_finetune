"""llm_seeds.py LO-HI <arguments of `dopt.cli llm`>: dopt.cli's llm command on the seeds LO..HI.
cmd_llm takes the seeds as range(--seeds), always from 0. This gives the module dopt.cli its own name `range`, which returns
LO..HI for that one call; everything else (episode ids, per-decision checkpoints, sampling seeds) is the harness's own."""
import builtins
import sys

from dopt import cli

LO, HI = (int(x) for x in sys.argv[1].split("-"))
assert 0 <= LO <= HI and "--seeds" not in sys.argv
cli.range = lambda *a: builtins.range(LO, HI + 1) if a == (HI + 1,) else builtins.range(*a)
cli.main(["llm", *sys.argv[2:], "--seeds", str(HI + 1)])
