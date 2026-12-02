"""kshot3 stop rules on the last three updates (coordinator 12-01 / 12-02), each a real stop ('stop rule: ...') after
which the kshot4 chain follows:
  mixed   mixed_group_share < .10 at three consecutive updates (after update 17's .104)
  mean R  the mean of the last three updates' mean R (mean_R_by_sample) < .82 (after updates 18-19: .831, .786)

    srun --jobid JOB --overlap -n1 -c1 python kshot3_stop_rules.py JOB [RUN_DIR]

Runs as a step on the job's own node (files it writes are seen at once by the processes there; no NFS cache delay
between nodes) and leaves the running gen / trainer untouched: it writes the stop files they already read. When the
trainer of update U is saving (upd_U/adapter.tmp or upd_U/adapter present, DONE not yet), it reads updates U-2, U-1, U
from their stats.json; if a rule holds it writes RUN/STOP (final) and the current launch's ctl STOP. The gen, waiting
for upd_U/DONE, leaves on the STOP; the trainer finishes update U (DONE) and leaves at the next update's wait. Exits
when RUN/STOP exists (whoever wrote it). Every update's adapter stays in upd_U/adapter (nothing rotates them).
"""
import glob
import json
import os
import sys
import time

JOB = sys.argv[1]
R = sys.argv[2] if len(sys.argv) > 2 else "/project/community/wxu2/kshot3"
CTL = os.path.join(R, "ctl_" + JOB)
MIXED_LIMIT, R_LIMIT = 0.10, 0.82


def ud(u):
    return os.path.join(R, "upd_%04d" % u)


def first_open():
    u = 1
    while os.path.exists(os.path.join(ud(u), "DONE")):
        u += 1
    return u


def stat(u, key):
    try:
        return float(json.load(open(os.path.join(ud(u), "stats.json")))[key])
    except Exception:                                            # noqa: BLE001
        return None


def log(msg):
    line = "%s %s" % (time.strftime("%F %T"), msg)
    print(line, flush=True)
    with open(os.path.join(R, "LOG.txt"), "a") as f:
        f.write(line + "\n")


def launch_ctl():
    ls = [d for d in glob.glob(os.path.join(CTL, "l[0-9]*")) if os.path.isdir(d)]
    return max(ls, key=lambda d: int(os.path.basename(d)[1:])) if ls else None


def verdict(u):
    """The stop text when a rule holds after update u, else None."""
    us = [u - 2, u - 1, u]
    mx = [stat(v, "mixed_group_share") for v in us]
    if all(m is not None and m < MIXED_LIMIT for m in mx):
        return "stop rule: mixed < .10 for 3 updates after update %d (%s)" % (
            u, ", ".join("%d: %.3f" % (v, m) for v, m in zip(us, mx)))
    rs = [stat(v, "mean_R_by_sample") for v in us]
    if all(r is not None for r in rs) and sum(rs) / 3 < R_LIMIT:
        return "stop rule: mean R of last 3 updates < .82 after update %d (%s; mean %.3f)" % (
            u, ", ".join("%d: %.3f" % (v, r) for v, r in zip(us, rs)), sum(rs) / 3)
    return None


def main():
    u0 = first_open()
    log("stop rules armed (job %s): after update U, mixed < %.2f at U-2..U, or mean R over U-2..U < %.2f; next update %d; "
        "recent mixed %s, mean R %s" % (JOB, MIXED_LIMIT, R_LIMIT, u0,
                                        {u: round(stat(u, "mixed_group_share") or -1, 3) for u in range(max(1, u0 - 3), u0)},
                                        {u: round(stat(u, "mean_R_by_sample") or -1, 3) for u in range(max(1, u0 - 3), u0)}))
    seen = None
    while True:
        if os.path.exists(os.path.join(R, "STOP")):
            log("stop rules: RUN/STOP present (%s): rules exit" % open(os.path.join(R, "STOP")).read().strip()[:160])
            return
        u = first_open()
        D = ud(u)
        saving = os.path.exists(os.path.join(D, "adapter.tmp")) or os.path.exists(os.path.join(D, "adapter"))
        if u >= 3 and saving and seen != u:
            why = verdict(u)
            if why:
                with open(os.path.join(R, "STOP"), "w") as f:
                    f.write(why + "\n")
                lc = launch_ctl()
                if lc:
                    with open(os.path.join(lc, "STOP"), "w") as f:
                        f.write(why + "\n")
                log("RL loop ended: %s (written while update %d's trainer saved; launch ctl %s)" % (why, u, lc))
                return
            seen = u
        time.sleep(1)


if __name__ == "__main__":
    main()
