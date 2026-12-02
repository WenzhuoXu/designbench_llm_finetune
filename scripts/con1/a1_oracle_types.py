"""The move-type definitions of drc /storage/wxu/con1/review_tmp/a1_oracle.py (sha1 e41e7237cedaa45acbc761aadb588514bda5a783,
11-26), copied verbatim: the only nodes copy_type.review_type_fns reads from that file (SIGN_VERBS, verb_of, sign_of).
copy_type.py uses this copy where the drc file is absent (Orchard)."""
SIGN_VERBS = {"SET_BASE_STOCK", "SET_REVIEW_PERIOD", "SET_CONDUCTANCE"}


def verb_of(m):
    return m["move"].split("(")[0].strip()


def sign_of(m):
    a = m.get("args") or {}
    if verb_of(m) in SIGN_VERBS and "v_old" in a and isinstance(a.get("args"), dict) and "v" in a["args"]:
        d = float(a["args"]["v"]) - float(a["v_old"])
        return "+" if d > 0 else ("-" if d < 0 else "0")
    return "na"
