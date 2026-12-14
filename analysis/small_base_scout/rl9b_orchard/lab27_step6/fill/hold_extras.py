# coordinator 12-13 20:0x: lab27_collect_t1c.py sorts states by draw order before ORDER_REVERSE, so in stage 84 run 2 the
# extra states (orders 7000-7236) come before the 90 step-4-role units of the 375 (T1pub_6043..6072). Hold every
# extra-state cs3 unit that is neither done nor claimed (claim with job "-", mtime 12 h ahead: never stale), so each
# session the running clients free goes to those 90 units. "release" removes exactly these hold files again.
# python3 hold_extras.py X hold|release|status
import json, os, sys, time
X, mode = sys.argv[1], sys.argv[2]
cl, dn = os.path.join(X, "run", "claims"), os.path.join(X, "run", "done")
TAG = "hold_for_375_2010"
if mode == "hold":
    n = 0
    for o in range(7000, 7237):
        for j in (1, 2, 3):
            u = "T1pub_%d__cs3_%d" % (o, j)
            p = os.path.join(cl, u)
            if os.path.exists(os.path.join(dn, u + ".json")) or os.path.exists(p):
                continue
            try:
                fd = os.open(p, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
            except FileExistsError:
                continue
            with os.fdopen(fd, "w") as f:
                json.dump({"job": "-", "restart": 0, "host": "hold", "pid": 0, "tag": TAG, "t": time.time()}, f)
            t = time.time() + 12 * 3600
            os.utime(p, (t, t))
            n += 1
    print("held", n)
elif mode == "release":
    n = 0
    for u in os.listdir(cl):
        p = os.path.join(cl, u)
        try:
            if json.load(open(p)).get("tag") == TAG:
                os.remove(p); n += 1
        except (OSError, ValueError):
            pass
    print("released", n)
else:
    c = set(os.listdir(cl))
    us = ["T1pub_%d__cs3_%d" % (o, j) for o in range(6043, 6073) for j in (1, 2, 3)]
    done = sum(os.path.exists(os.path.join(dn, u + ".json")) for u in us)
    claimed = sum(u in c for u in us)
    print("of the 90: done", done, "claimed", claimed, "neither", 90 - len([u for u in us if u in c or os.path.exists(os.path.join(dn, u + ".json"))]))
