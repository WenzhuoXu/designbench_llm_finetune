"""dopt.cli rows with the replay step off. The Flash episodes were generated and replay-verified on trace (rows_v4's
build there replayed them); on drc, XFOIL replays of T2 diverge from the trace results in 44 of 50 episodes (and one T3
episode), which would truncate rows the rows_v4 rule kept. Everything else in the selection (split, held-out
exclusion, failed/unfinished episodes, keep rules (a)/(b), phases, strata order) is dopt.rows unchanged.
usage: python rows_noreplay.py rows --episodes ... (the dopt.cli rows arguments)"""
import sys

import dopt.rows as R

_orig = R.episode_rows


def _no_replay(records, tok, env_factory, problems=None, replay=True):
    return _orig(records, tok, env_factory, problems, replay=False)


R.episode_rows = _no_replay

from dopt import cli  # noqa: E402

cli.main(sys.argv[1:])
