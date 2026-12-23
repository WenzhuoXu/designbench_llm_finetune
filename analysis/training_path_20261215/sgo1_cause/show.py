import json, sys
o = json.load(open(sys.argv[1])); part = sys.argv[2]
r = lambda x: None if x is None else round(x, 4)
if part == "1":
    print({k: o[k] for k in ("variant", "step", "G", "Z", "Z_tgt", "Z_anchor", "sigma", "rms_used", "lambda", "b_f", "teacher_rows", "kl_weight_per_token", "stop_kl_weight_per_position_target")})
    for f, x in o["item1"].items():
        print(f, "rows", x["rows"], "raw", {b: (v[0], r(v[1])) for b, v in x["raw"].items()}, "used", {b: r(v) for b, v in x["used"].items()})
        print("   pT@close mean/med", r(x["pT_at_close_mean"]), r(x["pT_at_close_median"]), "pS@close mean/med", r(x["pS_at_close_mean"]), r(x["pS_at_close_median"]), "pT last200", r(x["pT_last200_mean"]))
    for f, q in o["item3_quarters"].items():
        print("Q", f, "short", {k: r(v) for k, v in (q["shortest"] or {}).items()}, "\n     long", {k: r(v) for k, v in (q["longest"] or {}).items()}, "\n     corr", r(q["closed_corr_len_opd_think"]), q["closed_scored_n"], "budget", q["budget_n"])
    print("bins [n, opd_think, len, u]", json.dumps({k: {b: [v[0]] + [r(z) for z in v[1:]] for b, v in d.items()} for k, d in o["item3_bins"].items()}))
else:
    key = "item2_all" if part == "2a" else "item2_para"
    t = o[key]
    print(key, "types", t["types"])
    for side in ("pos", "neg"):
        print("--", side)
        print(" | ".join(f"{x['tok']!r} {x['sum_c']*1e6:.1f} n{x['n']} d{x['mean_delta_used']:.2f} p{x['mean_pos']:.0f}" for x in t[side]))
