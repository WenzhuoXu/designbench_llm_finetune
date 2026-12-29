#!/usr/bin/env python3
"""One AnalogGym amplifier call on AnalogGym's own benches.

Benches: AnalogGym commit 0a9d1390, AnalogGym/Amplifier/amp_spice_testbench/TB_Amplifier_ACDC.cir and
TB_Amplifier_Tran.cir, run as written except: (1) the netlist / design-variable / model includes point to absolute
paths (the model is corners/tt.spice of the repo's own RGNN_RL/mosfet_model/sky130_pdk.zip, the file the bench
includes); (2) the subcircuit name of the amplifier under test replaces HoiLee_AFFC_Pin_3; (3) PARAM_CLOAD is the
problem's load; (4) the .control blocks write the data to files instead of plotting, and the ACDC run adds one
noise analysis of the unity-gain buffer xop5 over the bench's own AC range (0.1 Hz to 1 GHz, ACDC line 91);
the four analyses run as four ngspice processes of the same bench (DC, AC, noise, tran); the noise run gives
Vindc "ac 1" because ngspice refuses a noise input source without an AC value.

Metrics follow the bench's .meas lines and AnalogGym/Amplifier/perf_extraction_amp.py:
  gain, CMRR, PSRR+/-: vdb at 0.1 Hz (ACDC lines 53-54, 66-67); GBW: first 0 dB crossing of vdb(opout) (line 55);
  PM: vp(opout) at that crossing in degrees (lines 56-57); TC = pp/avg/165 over -40..125 C in 0.1 C steps (lines
  74-78, 88), reported x1e6 as ppm/C; power = -I(VVDDdc) x 1.8 V at 25 C (80-81); vos = v(vout6) - VCM at 25 C (83-84);
  settling time and SR: perf_extraction_amp.analyze_amplifier_performance (copied below), d0 = 0.01 (line 120),
  settling = max(rise, fall); area = sqrt(sum L*W*M + sum R[ohm]*1e-3*5 + sum C[F]*1e12*1085) (lines 199-220);
  FOML = SR[V/us]*CL[pF]/P[mW], FOMS = GBW[MHz]*CL[pF]/P[mW] (paper Eq. 3); vn = integrated output noise of xop5.
Limits: paper Eq. 5.
"""
import argparse, json, math, os, re, shutil, subprocess, sys, tempfile, time
import numpy as np

AG = "/project/community/wxu2/dopt_b1_9b/lab27/t1op/stack/AnalogGym/Amplifier"   # Orchard copy of trace path
WORK = "/project/community/wxu2/dopt_b1_9b/lab27/t1op/stack/agfeas"   # Orchard copy of trace path
MODEL = WORK + "/mosfet_model/sky130_pdk/libs.tech/ngspice/corners/tt.spice"
NG = "/project/community/wxu2/dopt_b1_9b/lab27/t1op/stack/ngspice_trace/ngspice.sh"   # trace binary under trace glibc/libm
SPICEINIT = "set ngbehavior=hsa\nset ng_nomodcheck\nset skywaterpdk\nset num_threads=1\n"
VDD, VCM_RATIO = 1.8, 0.25
VCM = VDD * VCM_RATIO

# Paper Eq. 7 ranges, in the netlist's units (W, L in um; C in F; R in ohm; I in A); M integer
EQ7 = {"W": (0.2, 10.0), "L": (0.13, 1.0), "M": (1, 100), "C": (1e-12, 100e-12), "R": (100.0, 1e6), "I": (1e-6, 40e-6)}
# sky130 model bins (libs.ref/sky130_fd_pr/spice/sky130_fd_pr__{n,p}fet_01v8__tt.pm3.spice): lmin 0.15 um
SKY130_MIN = {"L": 0.15, "W": 0.42}
BOX = {k: (max(lo, SKY130_MIN.get(k, lo)), hi) for k, (lo, hi) in EQ7.items()}

LIMITS = [  # name, metric key, sense, value, normaliser
    ("PM>=45", "pm_deg", ">=", 45.0, 45.0), ("PM<=90", "pm_deg", "<=", 90.0, 90.0),
    ("Gain>100dB", "gain_dB", ">", 100.0, 100.0), ("Ts<1us", "ts_us", "<", 1.0, 1.0),
    ("PSRR+<-60dB", "psrr_pos_dB", "<", -60.0, 60.0), ("PSRR-<-60dB", "psrr_neg_dB", "<", -60.0, 60.0),
    ("CMRR<-60dB", "cmrr_dB", "<", -60.0, 60.0), ("vn<1mVrms", "vn_mVrms", "<", 1.0, 1.0),
    ("|vos|<0.5mV", "vos_abs_mV", "<", 0.5, 0.5), ("TC<100ppm/C", "tc_ppm", "<", 100.0, 100.0),
    ("Area<500", "area", "<", 500.0, 500.0)]
MISSING_VIOL = 10.0   # violation charged for a limit whose metric the bench did not produce

SI = {"f": 1e-15, "p": 1e-12, "n": 1e-9, "u": 1e-6, "m": 1e-3, "k": 1e3, "meg": 1e6, "g": 1e9, "t": 1e12}


def si(s):
    m = re.match(r"^\s*([-+]?[0-9.]+(?:[eE][-+]?[0-9]+)?)\s*(meg|[fpnumkgt])?", str(s), re.I)
    return float(m.group(1)) * SI.get((m.group(2) or "").lower(), 1.0)


def load_amp(amp):
    net = open(os.path.join(AG, "spice_netlist", amp)).read().replace("\r", "")
    sub = re.search(r"^\.subckt\s+(\S+)", net, re.I | re.M).group(1)
    dv = open(os.path.join(AG, "design_variables", amp)).read().replace("\r", "")
    vals = dict((k, si(v)) for k, v in re.findall(r"(\w+)\s*=\s*([^\s]+)", dv))
    kinds, owner = {}, {}
    for p in vals:
        m = re.match(r"MOSFET_(\d+_\d+)_([LWM])_(\w+?)_([NP])MOS$", p)
        if m and re.search(r"\b%s\b" % p, net):
            # t1op: the group number is part of the key, so the area sums every group (perf_extraction_amp.py 199-220)
            kinds[p], owner[p] = m.group(2), "MOSFET_%s_%s_%s" % (m.group(1), m.group(3), m.group(4))
            continue
        for pat, k in ((r"CAPACITOR_\d+$", "C"), (r"RESISTOR_\d+$", "R"), (r"CURRENT_\d+_BIAS$", "I")):
            if re.match(pat, p) and re.search(r"\b%s\b" % p, net):
                kinds[p], owner[p] = k, p
    fixed = {p: v for p, v in vals.items() if p not in kinds}
    return {"amp": amp, "netlist": net, "subckt": sub, "default": {p: vals[p] for p in kinds}, "kinds": kinds,
            "owner": owner, "fixed": fixed}


def bench_text(name, A, cl, params_path, net_path, ctrl):
    t = open(os.path.join(AG, "amp_spice_testbench", name)).read().replace("\r", "")
    t = t.replace(".include ../spice_netlist/HoiLee_AFFC_Pin_3", '.include "%s"' % net_path)
    t = t.replace(".include ../design_variables/HoiLee_AFFC_Pin_3", '.include "%s"' % params_path)
    t = t.replace(".include ../mosfet_model/sky130_pdk/libs.tech/ngspice/corners/tt.spice", '.include "%s"' % MODEL)
    t = re.sub(r"\.PARAM PARAM_CLOAD\s*=\s*\S+", ".PARAM PARAM_CLOAD = %g" % cl, t)
    t = t.replace("HoiLee_AFFC_Pin_3", A["subckt"])
    t = re.sub(r"\.control.*?\.endc", ctrl, t, flags=re.S)
    return t


CTRL_AC = """.control
set wr_singlescale
option numdgt=7
ac dec 10 0.1 1G
wrdata ac.txt vdb(opout) vp(opout) vdb(cm3) vdb(ppsr1) vdb(npsr1)
.endc"""
CTRL_DC = """.control
set wr_singlescale
option numdgt=7
DC temp -40 125 %g
wrdata dc.txt v(vout6) i(VVDDdc)
.endc"""
CTRL_NOISE = """.control
noise v(vout6) Vindc dec 10 0.1 1G
print onoise_total inoise_total
.endc"""
CTRL_TRAN = """.control
set wr_singlescale
option numdgt=7
tran 1u 4.01e-4
wrdata tran.txt v(visr) v(vout3)
.endc"""
OP_PARAMS = ("id", "gm", "gds", "vgs", "vds", "vth", "vdsat")


def ctrl_op(A):
    lines = [".control", "op"]
    for inst, model in re.findall(r"^(xm\w+)\s+\S+\s+\S+\s+\S+\s+\S+\s+(sky130_fd_pr__\w+)", A["netlist"], re.I | re.M):
        dev = "@m.xop5.%s.m%s" % (inst.lower(), model.lower())
        lines.append("print " + " ".join("%s[%s]" % (dev, q) for q in OP_PARAMS))
    lines += [".endc"]
    return "\n".join(lines)


# ---- copied from AnalogGym/Amplifier/perf_extraction_amp.py (lines 10-79), prints removed ----
def analyze_amplifier_performance(vinp, vout, time, d0):
    vinp = np.array(vinp); vout = np.array(vout); time = np.array(time)

    def get_step_parameters(vinp, time):
        dv = np.diff(vinp)
        t0 = time[np.where(dv > 0)[0][0]]
        t1 = time[np.where(dv < 0)[0][0]]
        v0 = np.median(vinp[time < t0])
        v1 = np.median(vinp[(time > t0) & (time < t1)])
        return v0, v1, t0, t1

    v0, v1, t0, t1 = get_step_parameters(vinp, time)
    pre_step_data = vout[time < t0]
    delta0 = (pre_step_data - v0) / v0
    d0_settle = np.mean(np.abs(delta0))
    stable = not np.any(np.abs(delta0) > d0)

    def find_settling_time_index(delta, d0):
        for i in range(len(delta)):
            if np.all(np.abs(delta[i:]) < d0):
                return i
        return None

    def get_slope_and_settling_time(vout, time, v0, v1, start_t, end_t, d0, mode):
        idx = (time >= start_t) & (time <= end_t)
        vout_segment = vout[idx]
        time_segment = time[idx]
        target_value = v0 + (v1 - v0) / 2
        idx_target = np.where(vout_segment >= target_value)[0][0] if np.any(vout_segment >= target_value) else None
        if idx_target is None:
            SR = np.nan
        else:
            SR = np.gradient(vout_segment, time_segment)[idx_target]
        if mode == 'positive':
            delta = (vout_segment - v1) / v1
        else:
            delta = (vout_segment - v0) / v0
        idx_settle = find_settling_time_index(delta, d0)
        if idx_settle is None:
            settling_time = np.nan
            d_settle = np.mean(np.abs(delta))
        else:
            settling_time = time_segment[idx_settle] - start_t
            d_settle = np.mean(np.abs(delta[idx_settle:]))
        # dopt addition (not upstream): spacing of the output points at the settling index
        res = float(time_segment[idx_settle] - time_segment[idx_settle - 1]) if idx_settle else None
        return SR, settling_time, d_settle, res

    SR_p, settling_time_p, d1_settle, res_p = get_slope_and_settling_time(vout, time, v0, v1, t0, t1, d0, 'positive')
    SR_n, settling_time_n, d2_settle, res_n = get_slope_and_settling_time(vout, time, v0, v1, t1, np.max(time), d0,
                                                                         'negative')
    return d0_settle, d1_settle, d2_settle, stable, SR_p, settling_time_p, SR_n, settling_time_n, res_p, res_n, t0, t1


def read_wr(p):
    if not os.path.exists(p) or os.path.getsize(p) == 0:
        return None
    try:
        a = np.loadtxt(p, ndmin=2)
    except ValueError:
        return None
    return a if a.size else None


def first_cross_down(f, y, level=0.0):
    for i in range(1, len(y)):
        if y[i - 1] > level >= y[i]:
            fr = (y[i - 1] - level) / (y[i - 1] - y[i])
            return i, fr, f[i - 1] + fr * (f[i] - f[i - 1])
    return None, None, None


def area_upstream(A, P):
    lwm = {}
    for p, k in A["kinds"].items():
        if k in "LWM":
            lwm.setdefault(A["owner"][p], {})[k] = P[p]
    s = sum(d["L"] * d["W"] * d["M"] for d in lwm.values())
    s += sum(P[p] * 1e-3 * 5 for p, k in A["kinds"].items() if k == "R")
    s += sum(P[p] * 1e12 * 1085 for p, k in A["kinds"].items() if k == "C")
    return math.sqrt(s)


def evaluate(A, P, cl, op=False, keep=None, tstep=0.1, dc_xop5_only=False, timeout=600):
    t_start = time.time()
    tmp = tempfile.mkdtemp(prefix="agf_", dir=os.environ.get("AGF_TMP", "/tmp"))
    out = {"metrics": {}, "errors": [], "notes": []}
    try:
        open(os.path.join(tmp, ".spiceinit"), "w").write(SPICEINIT)
        open(os.path.join(tmp, "amp.sp"), "w").write(A["netlist"])
        allp = dict(A["fixed"]); allp.update(P)
        open(os.path.join(tmp, "params.sp"), "w").write(
            "".join(".param %s=%r\n" % (k, float(v)) for k, v in sorted(allp.items())))
        pp, npth = os.path.join(tmp, "params.sp"), os.path.join(tmp, "amp.sp")
        decks = {"ac.cir": bench_text("TB_Amplifier_ACDC.cir", A, cl, pp, npth, CTRL_AC),
                 "dc.cir": bench_text("TB_Amplifier_ACDC.cir", A, cl, pp, npth, CTRL_DC % tstep),
                 "noise.cir": bench_text("TB_Amplifier_ACDC.cir", A, cl, pp, npth, CTRL_NOISE).replace(
                     "Vindc opin 0 'supply_voltage*VCM_ratio'", "Vindc opin 0 'supply_voltage*VCM_ratio' ac 1"),
                 "tran.cir": bench_text("TB_Amplifier_Tran.cir", A, cl, pp, npth, CTRL_TRAN)}
        if dc_xop5_only:   # the DC sweep reads only xop5 (vout6, VVDDdc); xop1-xop4 are separate instances
            decks["dc.cir"] = "\n".join(l for l in decks["dc.cir"].split("\n")
                                        if not re.match(r"\s*(xop[1-4]|cload[1-4]|lfb|cin|vcmac[12])\b", l, re.I))
        if op:
            decks["op.cir"] = bench_text("TB_Amplifier_ACDC.cir", A, cl, pp, npth, ctrl_op(A))
        for d, txt in decks.items():
            open(os.path.join(tmp, d), "w").write(txt)
        procs = {d: subprocess.Popen([NG, "-b", d], cwd=tmp, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                     text=True) for d in decks}
        logs = {}
        for d, pr in procs.items():
            try:
                logs[d], _ = pr.communicate(timeout=timeout)
            except subprocess.TimeoutExpired:
                pr.kill(); logs[d] = pr.communicate()[0] + "\nTIMEOUT after %d s" % timeout
        for d, lg in logs.items():
            for l in lg.splitlines():
                if "<<NAN" in l:      # t1op: a printed value that is not a number, not an error message
                    continue
                if re.search(r"error|fatal|timeout|could not|singular|too small|aborted", l, re.I) \
                        and len(out["errors"]) < 12:
                    out["errors"].append("%s: %s" % (d, l.strip()))
        M = out["metrics"]
        dc, ac, tr = (read_wr(os.path.join(tmp, n)) for n in ("dc.txt", "ac.txt", "tran.txt"))
        if dc is not None:
            T, vo, idd = dc[:, 0], dc[:, 1], dc[:, 2]
            i25 = int(np.argmin(np.abs(T - 25.0)))
            M["power_mW"] = float(-idd[i25] * VDD * 1e3)
            M["vos_mV"] = float((vo[i25] - VCM) * 1e3)
            M["vos_abs_mV"] = abs(M["vos_mV"])
            M["vout_T_min_V"], M["vout_T_max_V"] = float(vo.min()), float(vo.max())
            M["tc_ppm"] = float((vo.max() - vo.min()) / vo.mean() / 165.0 * 1e6)
        if ac is not None:
            f, g, ph, cm, pp, pn = (ac[:, i] for i in range(6))
            M["gain_dB"], M["cmrr_dB"], M["psrr_pos_dB"], M["psrr_neg_dB"] = (float(x[0]) for x in (g, cm, pp, pn))
            i, fr, ugf = first_cross_down(f, g)
            if ugf is not None:
                phx = ph[i - 1] + fr * (ph[i] - ph[i - 1])
                M["gbw_Hz"] = float(ugf)
                M["pm_deg"] = float(phx * 180 / 3.1416)
                M["pm_deg_wrapped"] = float((M["pm_deg"] + 180.0) % 360.0 - 180.0)
                if abs(ph[i] - ph[i - 1]) > math.pi:
                    out["notes"].append("phase wraps between the two points around the 0 dB crossing")
            else:
                out["notes"].append("no 0 dB crossing of vdb(opout) in 0.1 Hz..1 GHz")
        mo = re.search(r"onoise_total\s*=\s*([-+0-9.eE]+)", logs.get("noise.cir", ""))
        mi = re.search(r"inoise_total\s*=\s*([-+0-9.eE]+)", logs.get("noise.cir", ""))
        if mo:
            M["vn_mVrms"] = float(mo.group(1)) * 1e3
        if mi:
            M["vn_in_mVrms"] = float(mi.group(1)) * 1e3
        if tr is not None:
            t, vin, vout = tr[:, 0], tr[:, 1], tr[:, 2]
            try:
                (d0s, d1s, d2s, stable, srp, tsp, srn, tsn, resp, resn, t0, t1) = analyze_amplifier_performance(
                    vin, vout, t, 0.01)
                M.update({"stable_pre_step": bool(stable), "sr_rise_V_per_us": float(abs(srp)) / 1e6,
                          "sr_fall_V_per_us": float(abs(srn)) / 1e6,
                          "ts_rise_us": None if np.isnan(tsp) else float(tsp) * 1e6,
                          "ts_fall_us": None if np.isnan(tsn) else float(tsn) * 1e6,
                          "ts_rise_resolution_us": None if resp is None else resp * 1e6,
                          "ts_fall_resolution_us": None if resn is None else resn * 1e6,
                          "tran_points": int(t.size), "step_t0_us": float(t0) * 1e6, "step_t1_us": float(t1) * 1e6,
                          "d_settle": float(max(d0s, d1s, d2s))})
                if not (np.isnan(srp) or np.isnan(srn)):
                    M["sr_V_per_us"] = min(M["sr_rise_V_per_us"], M["sr_fall_V_per_us"])
                if M["ts_rise_us"] is not None and M["ts_fall_us"] is not None:
                    M["ts_us"] = max(M["ts_rise_us"], M["ts_fall_us"])
                else:
                    out["notes"].append("output does not settle within 1%% in the step window (rise %s, fall %s)"
                                        % (M["ts_rise_us"], M["ts_fall_us"]))
                ne = (t > t0) & (t < t0 + 2e-6)
                M["tran_points_first_2us_after_rise"] = int(ne.sum())
            except Exception as e:   # noqa
                out["errors"].append("tran extraction: %r" % e)
        M["area"] = area_upstream(A, P)
        if "power_mW" in M and M["power_mW"] > 0:
            if "sr_V_per_us" in M:
                M["foml"] = M["sr_V_per_us"] * cl * 1e12 / M["power_mW"]
            if "gbw_Hz" in M:
                M["foms"] = M["gbw_Hz"] / 1e6 * cl * 1e12 / M["power_mW"]
        if op:
            out["op_text"] = "\n".join(l for l in logs.get("op.cir", "").splitlines() if l.lstrip().startswith("@m"))
        if keep:
            shutil.copytree(tmp, keep, dirs_exist_ok=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    met, viol = {}, 0.0
    for name, key, sense, lim, nz in LIMITS:
        v = out["metrics"].get(key)
        if v is None or (isinstance(v, float) and math.isnan(v)):
            met[name] = None; viol += MISSING_VIOL; continue
        if sense in (">", ">="):
            ok = v > lim if sense == ">" else v >= lim
            viol += max(0.0, lim - v) / nz
        else:
            ok = v < lim if sense == "<" else v <= lim
            viol += max(0.0, v - lim) / nz
        met[name] = bool(ok)
    out.update({"met": met, "n_met": sum(1 for v in met.values() if v), "n_limits": len(met),
                "feasible": all(v is True for v in met.values()), "violation": viol,
                "seconds": time.time() - t_start})
    return out


def clip_to_box(A, P):
    Q = {}
    for p, v in P.items():
        lo, hi = BOX[A["kinds"][p]]
        v = min(max(v, lo), hi)
        Q[p] = float(round(v)) if A["kinds"][p] == "M" else v
    return Q


def fmt_params(A, P):
    rows = []
    for p in sorted(P, key=lambda q: (A["owner"][q], q)):
        k, v = A["kinds"][p], P[p]
        s = {"W": "%.4g um", "L": "%.4g um", "M": "%d", "C": "%.4g pF", "R": "%.4g kohm", "I": "%.4g uA"}[k]
        s = s % ({"C": v * 1e12, "R": v / 1e3, "I": v * 1e6}.get(k, v) if k != "M" else int(v))
        rows.append("%s=%s" % (p, s))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("amp"); ap.add_argument("--cl-pF", type=float, required=True)
    ap.add_argument("--base", default="default", help="'default' (upstream design_variables), or a json file / jsonl:N")
    ap.add_argument("--set", nargs="*", default=[], help="NAME=value overrides (SPICE suffixes allowed)")
    ap.add_argument("--log"); ap.add_argument("--tag", default="")
    ap.add_argument("--op", action="store_true"); ap.add_argument("--no-clip", action="store_true")
    ap.add_argument("--keep")
    ap.add_argument("--tstep", type=float, default=0.1)
    ap.add_argument("--dc-xop5-only", action="store_true")
    a = ap.parse_args()
    A = load_amp(a.amp)
    if a.base == "default":
        P = dict(A["default"])
    elif ":" in a.base and a.base.split(":")[0].endswith(".jsonl"):
        fn, n = a.base.rsplit(":", 1)
        P = dict(json.loads(open(fn).read().splitlines()[int(n)])["params"])
    else:
        P = dict(json.load(open(a.base))["params"])
    for s in a.set:
        k, v = s.split("=", 1)
        if k not in A["kinds"]:
            sys.exit("unknown variable %s; variables: %s" % (k, sorted(A["kinds"])))
        P[k] = si(v)
    clipped = {}
    if not a.no_clip:
        Q = clip_to_box(A, P)
        clipped = {k: (P[k], Q[k]) for k in P if Q[k] != P[k]}
        P = Q
    r = evaluate(A, P, a.cl_pF * 1e-12, op=a.op, keep=a.keep, tstep=a.tstep, dc_xop5_only=a.dc_xop5_only)
    rec = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "amp": a.amp, "cl_pF": a.cl_pF, "tag": a.tag,
           "dc_temp_step_C": a.tstep, "dc_xop5_only": a.dc_xop5_only,
           "params": P, "clipped_to_box": clipped, **{k: r[k] for k in ("metrics", "met", "n_met", "n_limits",
                                                                        "feasible", "violation", "errors", "notes",
                                                                        "seconds")}}
    if a.log:
        with open(a.log, "a") as fh:
            fh.write(json.dumps(rec) + "\n")
        rec["log_line"] = sum(1 for _ in open(a.log)) - 1
    print("AMP %s  CL %g pF  feasible %s  met %d/%d  violation %.4g  %.1f s%s" % (
        a.amp, a.cl_pF, r["feasible"], r["n_met"], r["n_limits"], r["violation"], r["seconds"],
        ("  log line %d" % rec["log_line"]) if a.log else ""))
    print("PARAMS " + "  ".join(fmt_params(A, P)))
    if clipped:
        print("CLIPPED to box: %s" % clipped)
    print("METRICS " + "  ".join("%s=%.5g" % (k, v) if isinstance(v, float) else "%s=%s" % (k, v)
                                 for k, v in sorted(r["metrics"].items())))
    print("LIMITS " + "  ".join("%s:%s" % (k, {True: "ok", False: "FAIL", None: "n/a"}[v]) for k, v in r["met"].items()))
    for e in r["errors"]:
        print("ERR " + e)
    for n in r["notes"]:
        print("NOTE " + n)
    if a.op:
        print(r.get("op_text", ""))


if __name__ == "__main__":
    main()
