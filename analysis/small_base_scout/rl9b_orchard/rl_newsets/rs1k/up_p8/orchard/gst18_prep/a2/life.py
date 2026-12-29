"""life.py SECONDS: ages of this user's ngspice processes on this node over SECONDS, from /proc start ticks. Reads only."""
import os, sys, time
HZ, T0, seen, uid = os.sysconf("SC_CLK_TCK"), time.time(), {}, os.getuid()
while time.time() - T0 < float(sys.argv[1]):
    up = float(open("/proc/uptime").read().split()[0])
    for p in os.listdir("/proc"):
        if p.isdigit():
            try:
                if os.stat("/proc/" + p).st_uid != uid or b"ngspice" not in open("/proc/%s/cmdline" % p, "rb").read():
                    continue
                f = open("/proc/%s/stat" % p).read().rsplit(")", 1)[1].split()
                if f[0] == "Z":
                    continue
                k = (p, f[19])
                seen[k] = (time.clock_gettime(time.CLOCK_BOOTTIME) - int(f[19]) / HZ, (int(f[11]) + int(f[12])) / HZ)
            except (OSError, IndexError):
                pass
    time.sleep(1)
a = sorted(seen.values())
print("processes", len(a), "| last seen age s: median %.0f p95 %.0f max %.0f" % (a[len(a) // 2][0], a[int(.95 * len(a))][0], a[-1][0]), "| cpu s of the oldest %.0f, max cpu %.0f" % (a[-1][1], max(c for _, c in a)))
