"""diag2 (review 12-29, JOB1_SPEC_final.md 4.2): losses_diag1.py's loss (dopt_diag1 = losses_mpr1.py's, KL recorded per term) with this stage's terms:
paid (mark below -.5), T2pub .1, T3 .2, T1pub .4 (repair and improve states). <run>/kl_terms.jsonl, one line per micro-batch."""
from __future__ import annotations

from dopt_rl import losses_diag1 as D1

TERMS = {"paid": None, "T2pub": 0.1, "T3": 0.2, "T1pub": 0.4}
D1.TERMS = TERMS                                            # read by losses_diag1._record at each call
