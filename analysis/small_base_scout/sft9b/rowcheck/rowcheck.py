"""Row check (coordinator 12-04 09:12, item 2): for every SFT row of rows_v4 (the 3,000 rows; flag the 2,937 that
rows_9b kept), the environment's outcome of that decision in the Flash source episode: solve / refused / malformed /
other, and the refusal cause. Join: row (episode_id, j) -> the j-th decision record (0-based) of the source episode;
checked by comparing the row's ACTION line with the decision's action_text and the row's call with outcome.call.

python rowcheck.py ROWS_V4 ROWS_9B TEACHER_ROOT OUT_PREFIX
"""
import collections
import glob
import json
import os
import re
import sys


def cause(reason):
    r = reason or ""
    if re.search(r"closer than [\d.]+ ?mm", r):
        return "clearance < 1 mm"
    if "clamp zone" in r or "cold-plate rail" in r:
        return "clamp zone"
    if re.search(r"takes \d+ argument", r):
        return "wrong argument count"
    if "must be one of" in r or "unknown" in r.lower() or "no such" in r.lower():
        return "invalid name"
    m = re.search(r"resulting design: refused \(([^)]*)\)", r)
    return "other: " + (m.group(1) if m else r[:80])


def action_of(text):
    m = re.findall(r"ACTION:\s*(.+)", text or "")
    return re.sub(r"\s+", "", m[-1]) if m else None


def main():
    rows_v4, rows_9b, troot, out = sys.argv[1:5]
    kept = set()
    for line in open(rows_9b, encoding="utf-8"):
        h = line[:4000]
        kept.add((re.search(r'"episode_id": "([^"]*)"', h).group(1), int(re.search(r'"j": (\d+)', h).group(1))))
    eps = {}
    for p in glob.glob(os.path.join(troot, "**", "*.jsonl"), recursive=True):
        eid, ds = None, []
        for l in open(p, encoding="utf-8"):
            if not l.strip():
                continue
            r = json.loads(l)
            eid = eid or r.get("episode_id")
            if r.get("type") == "decision":
                ds.append({"outcome": r.get("outcome") or {}})
        if eid:
            eps[eid] = ds
    # all decisions of the source episodes (comparison)
    allk = collections.defaultdict(collections.Counter)
    allc = collections.defaultdict(collections.Counter)
    for eid, ds in eps.items():
        fam = eid.split("_")[0]
        for d in ds:
            o = d.get("outcome") or {}
            allk[fam][o.get("kind")] += 1
            if o.get("kind") == "refused":
                allc[fam][cause(o.get("reason"))] += 1
    res = {}
    for scope in ("rows_v4", "rows_9b"):
        res[scope] = {}
    stat = {s: collections.defaultdict(lambda: {"rows": 0, "kind": collections.Counter(), "cause": collections.Counter(),
                                                 "phase_refused": collections.Counter(), "phase_rows": collections.Counter(),
                                                 "join_missing": 0, "action_match": 0, "action_checked": 0, "call_match": 0})
            for s in ("rows_v4", "rows_9b")}
    examples = collections.defaultdict(list)
    for line in open(rows_v4, encoding="utf-8"):
        r = json.loads(line)
        fam, eid, j, ph = r["family"], r["episode_id"], r["j"], r["phase"]
        scopes = ["rows_v4"] + (["rows_9b"] if (eid, j) in kept else [])
        ds = eps.get(eid)
        d = ds[j] if ds is not None and j < len(ds) else None
        tgt = r["messages"][-1]["content"] if r["messages"] and r["messages"][-1]["role"] == "assistant" else ""
        for s in scopes:
            st = stat[s][fam]
            st["rows"] += 1
            st["phase_rows"][ph] += 1
            if d is None:
                st["join_missing"] += 1
                continue
            o = d.get("outcome") or {}
            st["kind"][o.get("kind")] += 1
            if o.get("call") == r.get("call"):
                st["call_match"] += 1
            a_row, a_ep = action_of(tgt), re.sub(r"\s+", "", o.get("action_text") or "") or None
            if a_row and a_ep:
                st["action_checked"] += 1
                st["action_match"] += (a_row == a_ep)
            if o.get("kind") == "refused":
                c = cause(o.get("reason"))
                st["cause"][c] += 1
                st["phase_refused"][ph] += 1
                if s == "rows_v4" and len(examples[(fam, c)]) < 2:
                    examples[(fam, c)].append({"row": "%s#%d" % (eid, j), "reason": (o.get("reason") or "")[-300:]})
    L = ["# Row check: environment outcome of the SFT target actions (rows_v4 vs Flash source episodes)", ""]
    J = {"scopes": {}, "source_all_decisions": {}, "examples": {}}
    for s in ("rows_v4", "rows_9b"):
        L += ["## %s" % ("rows_v4 (3,000 selected rows)" if s == "rows_v4" else "rows_9b (2,937 rows trained in run1e1c)"), "",
              "| family | rows | solve | refused | malformed | other kinds | refused share | clearance < 1 mm | clamp zone | wrong argument count | invalid name | other refusal | refused in repair / improve rows | join: missing / call match / action match |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        J["scopes"][s] = {}
        for fam in sorted(stat[s]):
            st = stat[s][fam]
            k = st["kind"]
            other_k = sum(v for kk, v in k.items() if kk not in ("solve", "refused", "malformed"))
            cs = st["cause"]
            oth = sum(v for kk, v in cs.items() if kk.startswith("other"))
            n = st["rows"] - st["join_missing"]
            L.append("| %s | %d | %d | %d | %d | %d | %.3f | %d | %d | %d | %d | %d | %d/%d of %d/%d | %d / %d / %d of %d |" % (
                fam, st["rows"], k["solve"], k["refused"], k["malformed"], other_k, k["refused"] / max(1, n),
                cs["clearance < 1 mm"], cs["clamp zone"], cs["wrong argument count"], cs["invalid name"], oth,
                st["phase_refused"]["repair"], st["phase_refused"]["improve"], st["phase_rows"]["repair"], st["phase_rows"]["improve"],
                st["join_missing"], st["call_match"], st["action_match"], st["action_checked"]))
            J["scopes"][s][fam] = {"rows": st["rows"], "kind": dict(k), "cause": dict(cs), "refused_share": k["refused"] / max(1, n),
                                   "phase_rows": dict(st["phase_rows"]), "phase_refused": dict(st["phase_refused"]),
                                   "join_missing": st["join_missing"], "call_match": st["call_match"],
                                   "action_match": st["action_match"], "action_checked": st["action_checked"]}
        L.append("")
    L += ["## For comparison: all decisions of the 200 Flash source episodes", "",
          "| family | decisions | solve | refused | malformed | refused share | clearance < 1 mm | clamp zone | wrong argument count | invalid name | other refusal |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for fam in sorted(allk):
        k, cs = allk[fam], allc[fam]
        n = sum(k.values())
        oth = sum(v for kk, v in cs.items() if kk.startswith("other"))
        L.append("| %s | %d | %d | %d | %d | %.3f | %d | %d | %d | %d | %d |" % (
            fam, n, k["solve"], k["refused"], k["malformed"], k["refused"] / max(1, n), cs["clearance < 1 mm"], cs["clamp zone"],
            cs["wrong argument count"], cs["invalid name"], oth))
        J["source_all_decisions"][fam] = {"kind": dict(k), "cause": dict(cs)}
    L += ["", "Source episodes found: %d" % len(eps), ""]
    J["examples"] = {"%s|%s" % k: v for k, v in examples.items()}
    other_causes = collections.Counter()
    for fam in stat["rows_v4"]:
        for kk, v in stat["rows_v4"][fam]["cause"].items():
            if kk.startswith("other"):
                other_causes[kk] += v
    if other_causes:
        L += ["Other refusal causes in rows_v4: " + "; ".join("%s (%d)" % kv for kv in other_causes.most_common(10)), ""]
    json.dump(J, open(out + ".json", "w"), indent=1)
    open(out + ".md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
