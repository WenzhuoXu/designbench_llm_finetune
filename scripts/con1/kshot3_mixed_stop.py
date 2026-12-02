"""kshot3 stop rule on the mixed-group share (coordinator 12-01, after update 17's .104): if mixed < .10 at three
consecutive updates, kshot3 ends after the third with a real stop ('stop rule: ...'), so the kshot4 chain follows.

    srun --jobid JOB --overlap -n1 -c1 python kshot3_mixed_stop.py JOB [RUN_DIR]

Runs as a step on the job's own node (files it writes are seen at once by the processes there; no NFS cache delay
between nodes) and leaves the running gen / trainer untouched: it writes the stop files they already read. When the
trainer of update U is saving (upd_U/adapter.tmp or upd_U/adapter present, DONE not yet), it reads mixed_group_share of
updates U-2, U-1, U from their stats.json; if all three are below .10 it writes RUN/STOP (final) and the current launch's
ctl STOP. The gen, waiting for upd_U/DONE, leaves on the STOP; the trainer finishes update U (DONE) and leaves at the
next update's wait. Exits when RUN/STOP exists (whoever wrote it).
"""
import glob
import json
import os
import sys
import time

JOB = sys.argv[1]
R = sys.argv[2] if len(sys.argv) > 2 else "/project/community/wxu2/kshot3"
CTL = os.path.join(R, "ctl_" + JOB)
LIMIT = 0.10


def ud(u):
    return os.path.join(R, "upd_%04d" % u)


def first_open():
    u = 1
    while os.path.exists(os.path.join(ud(u), "DONE")):
        u += 1
    return u


def mixed(u):
    try:
        return float(json.load(open(os.path.join(ud(u), "stats.json")))["mixed_group_share"])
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


def main():
    u0 = first_open()
    log("mixed rule armed (job %s): kshot3 ends after the third consecutive update with mixed < %.2f; next update %d; "
        "recent mixed %s" % (JOB, LIMIT, u0, {u: mixed(u) for u in range(max(1, u0 - 3), u0)}))
    seen = None
    while True:
        if os.path.exists(os.path.join(R, "STOP")):
            log("mixed rule: RUN/STOP present (%s): rule exits" % open(os.path.join(R, "STOP")).read().strip()[:160])
            return
        u = first_open()
        D = ud(u)
        saving = os.path.exists(os.path.join(D, "adapter.tmp")) or os.path.exists(os.path.join(D, "adapter"))
        if u >= 3 and saving and seen != u:
            ms = [mixed(u - 2), mixed(u - 1), mixed(u)]
            if all(m is not None and m < LIMIT for m in ms):
                why = "stop rule: mixed < .10 for 3 updates after update %d (%s)" % (
                    u, ", ".join("%d: %.3f" % (u - 2 + i, m) for i, m in enumerate(ms)))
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
