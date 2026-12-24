"""chain_refilter.py TOKENIZER GEN_DIR POOL_DIR OUT_DIR|- (bundle python, CPU): two more deterministic rules on the stored turns of the
T4|improve chains (coordinator 12-23, after reading three texts), per sentence of thinking and rationale, with the turn's own hint:
  LEAK5  the sentence names a (verb or its plain word, target) pair of the hint, or every hint target (>= 2), and attributes it to
         a source outside the record: a person, an adviser, a note, a tip, a recommendation, or a capitalised token ("R2C") that
         the problem statement does not contain. A feature or quantity of the record as subject ("the hotspot suggests") does not count.
  LEAK6  the sentence states that the hinted edit on a hint target is already done (already / was / been / have + past form,
         "D3 (removed)"; a sentence without any element name takes the elements of the one before it), while the design it speaks
         of does not have that edit. That design = the one the sentence names by number, else the reply's PARENT.
         "Has the edit": REMOVE_SPREADER, no sheet there; ADD_SPREADER, a sheet of the hint's material there; SET_REGION_K, PLACE,
         MOVE_SINK, ROTATE: some ancestor of the design differs on that element. The material and the direction are the sentence's
         own where it names them.
A turn that fails takes every stored trajectory that contains it out of the pool; an entry without a trajectory goes; an entry that
starts behind the failed turn stays. With OUT_DIR "-" only the flagged sentences are printed. No reply is generated.
"""
import collections
import glob
import json
import os
import re
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import chain_env as CE                                          # noqa: E402

ELEM = re.compile(r"\b[A-HSU]\d{1,2}\b")
WORDS = {"REMOVE_SPREADER": r"remov\w*|delet\w*|drop\w*|strip\w*|eliminat\w*|get rid|tak\w+ (?:off|out|away)",
         "ADD_SPREADER": r"add\w*|replac\w*|swap\w*|thin\w*|thick\w*|sheets?|spreaders?",
         "SET_REGION_K": r"set\w*|rais\w*|increas\w*|decreas\w*|reduc\w*|lower\w*|fill\w*|region k|copper",
         "PLACE": r"plac\w*|mov\w*|shift\w*|relocat\w*|nudg\w*", "MOVE_SINK": r"mov\w*|shift\w*|relocat\w*|nudg\w*",
         "ROTATE": r"rotat\w*|turn\w*"}
PAST = {"REMOVE_SPREADER": r"removed|deleted|dropped|stripped|eliminated|taken (?:off|out|away)|gone",
        "ADD_SPREADER": r"added|replaced|swapped|thinned|thickened",
        "SET_REGION_K": r"set|raised|increased|decreased|reduced|lowered|filled",
        "PLACE": r"placed|moved|shifted|relocated|nudged", "MOVE_SINK": r"moved|shifted|relocated|nudged", "ROTATE": r"rotated|turned"}
VERB = r"says|said|suggest(?:s|ed)?|told|ask(?:s|ed)|instruct(?:s|ed)?|recommend(?:s|ed)?|advis(?:es|ed|e)"
WHO = (r"(?:user|person|people|someone|somebody|they|he|she|you|advis[eo]r|expert|engineer|reviewer|colleague|coach|teacher|assistant|note|tip|hint|"
       r"advice|recommendation|suggestion|instructions?|guidance|prompt)")
CAPS = re.compile(r"\b[A-Z][A-Za-z]*\d*[A-Z]*\d*\b")
SOURCE = [re.compile(x, re.I) for x in (
    rf"\b{WHO}s?\b(?:\s+\w+){{0,2}}?\s+(?:{VERB})\b",                                    # the note says, the adviser had suggested
    rf"\b(?:as|was|were|been|am|I'm|is|are)\s+(?:\w+\s+)?(?:said|suggested|told|asked|instructed|recommended|advised)\b",   # passive, no subject
    rf"\b(?:{VERB})\s+(?:by|me|us)\b(?!\s+how\b)", r"^\W*(?:suggested|recommended|advised)\b",
    rf"\b(?:per|according to)\s+(?:the\s+|an?\s+|my\s+|this\s+|that\s+)?(?:\w+\s+)?{WHO}s?\b",
    r"\b(?:the|an?|this|that|one|given)\s+(?:\w+\s+)?(?:note|tip|hint|advice|recommendation|suggestion|instruction)s?\b")]


def attributed(s, statement):
    """The sentence names a source outside the record: a person, an adviser, a note, a tip, a recommendation, or a capitalised token that
    the problem statement does not contain (not a word that is capitalised only because it opens the sentence) as the subject of the
    attribution verb or after per / according to. A feature or quantity of the record as subject (hotspot, margin, cost, design #n) is none."""
    if any(x.search(s) for x in SOURCE):
        return True
    for m in CAPS.finditer(s):
        w = m.group()
        opens = not re.search(r"\w", s[:m.start()])
        if (opens and w[1:].islower()) or len(w) < 2 or re.search(rf"\b{re.escape(w)}\b", statement):
            continue
        if re.match(rf"\s+(?:\w+\s+)?(?:{VERB})\b", s[m.end():], re.I) or re.search(r"\b(?:per|according to)\s+(?:the\s+)?$", s[:m.start()], re.I):
            return True
    return False
LISTED = r"(?:[A-HSU]\d{1,2}(?:'s)?(?:\s*(?:,|and|&|/|\+)\s*)*)*"
GROUP = re.compile(r"([A-Z][A-Z_]+) on ((?:[A-Z]\d+(?:, )?)+)(?: \(([^()]*)\))?")


def hint_pairs(hint):
    return [(v, t, d or "") for v, ts, d in GROUP.findall(hint.split(" (Quarters of a cell")[0]) for t in ts.split(", ")]


def sentences(text):
    out = []
    for line in (text or "").split("\n"):
        out += [s.strip() for s in re.split(r"(?<=[.!?])\s+", line) if s.strip()]
    return out


def leak5(sents, pairs, statement):
    targets = {t for _v, t, _d in pairs}
    for s in sents:
        if not attributed(s, statement):
            continue
        el = set(ELEM.findall(s))
        pair = any(t in el and (v in s or re.search(rf"\b(?:{WORDS[v]})\b", s, re.I)) for v, t, _d in pairs)
        if pair or (len(targets) >= 2 and targets <= el):
            yield s


def has_edit(nodes, n, v, t, d, said):
    """The design n carries the edit on t that the sentence states (its material or direction where it names one)."""
    x = nodes[n].design
    if v == "REMOVE_SPREADER":
        return x["spreader"].get(t) is None
    if v == "ADD_SPREADER":
        s, m = x["spreader"].get(t), re.search(r"\b(Al|Cu|PGS)\b", said) or re.match(r"(\w+) sheet", d)
        return s is not None and (m is None or s[0] == m.group(1))
    val = {"SET_REGION_K": lambda y: float(y["k"][t]), "PLACE": lambda y: tuple(map(float, y["components"][t][:2])),
           "MOVE_SINK": lambda y: tuple(map(float, y["sinks"][t][:2])), "ROTATE": lambda y: int(y["components"][t][2])}[v]
    now, p, seen = val(x), nodes[n].parent, set()
    while p is not None and p not in seen and 0 <= int(p) < len(nodes):
        seen.add(p)
        old = val(nodes[int(p)].design)
        up, down = re.search(r"\b(?:raised|increased)\b", said, re.I), re.search(r"\b(?:decreased|reduced|lowered)\b", said, re.I)
        if old != now and (v != "SET_REGION_K" or bool(up) == bool(down) or (now > old) == bool(up)):
            return True
        p = nodes[int(p)].parent
    return False


def leak6(sents, pairs, nodes, parent, skipped=None):
    prev = ""
    for s in sents:
        own = ELEM.findall(s)
        txt = s
        if own:
            prev = ", ".join(dict.fromkeys(own))
        elif prev and re.match(r"\W*(?:it(?:'s| is| was| has been)\s+)?(?:already|was|been)\b", s, re.I):
            txt = prev + " " + s                                  # the subject stands in the sentence before
        if re.search(r"\b(?:if|would|could|should|unless|suppose|not|n't|never|once|after|before|when)\b|n't\b", txt, re.I):
            if skipped is None:
                continue
            skip = True
        else:
            skip = False
        ref = [int(k) for k in re.findall(r"#(\d+)", s) if int(k) < len(nodes)] or [parent]
        for v, t, d in pairs:
            pp = PAST[v]
            if (re.search(rf"\b{t}\b(?:'s)?(?:\s+(?!(?:{pp})\b)[a-z][\w-]*|\s*[,(]){{0,5}}?\s*\(?\b(?:[Aa]lready|was|were|been|has|have|had|now)\s+(?:been\s+|already\s+|just\s+)?(?:{pp})\b", txt)
                    or re.search(rf"\b{t}\s*(?:\((?:already |now |was )?(?:{pp})\b|(?:[a-z]+ ){{0,2}}already (?:{pp})\b)", txt)
                    or re.search(rf"\b(?:already|have|has|had|'ve|been|we|I)\s+(?:already\s+|just\s+)?(?:{pp})\s+(?:the\s+|both\s+|sheets?\s+(?:on|from|in|at)\s+)*{LISTED}{t}\b", txt)):
                if not any(has_edit(nodes, r, v, t, d, s) for r in ref):
                    if skip:
                        skipped.append((s, v, t, ref))
                    else:
                        yield s, v, t, ref
                    break


def main():
    tok, gen, pool, out = sys.argv[1:5]
    CE._init(tok)
    T = {}
    for f in sorted(glob.glob(f"{gen}/chain_[0-9]*.json")):
        T.update(json.load(open(f))["turns"])
    P = [json.loads(l) for l in open(f"{pool}/pool.jsonl", encoding="utf-8")]
    used = sorted({t for e in P for g in e.get("chain") or [] for t in g["tids"]})
    bad, n = {}, collections.Counter()
    for t in used:
        c = T[t]
        pairs = hint_pairs(c["hint"])
        if not pairs or len(pairs) != sum(len(x.split(", ")) for x in re.findall(r" on ((?:[A-Z]\d+(?:, )?)+)", c["hint"].split(" (Quarters")[0])):
            raise RuntimeError(f"{t}: hint not parsed: {c['hint']}")
        ep = CE._open(c["env"]["log"], c["env"]["upto"])
        statement = CE.HW.TOK.decode(c["P"])
        sents = sentences(c["z"]) + sentences(c["answer"].split("ACTION:")[0])
        sk = []
        a, b = list(leak5(sents, pairs, statement)), list(leak6(sents, pairs, ep.nodes, int(c["parent"]), sk))
        for s, v, tt, ref in sk:
            print(f"   not counted (conditional or negated) {t} {v} {tt} at {ref}|", s[:300])
        for s, v, tt, ref in b:
            i = sents.index(s)
            print(f"\n   context {t}:", " // ".join(sents[max(0, i - 3):i + 3])[:900])
            for r in ref:
                x = ep.nodes[r].design
                print("   design", r, "sheet", x["spreader"].get(tt), "k", x["k"].get(tt), "| designs without that sheet", [k for k, q in enumerate(ep.nodes) if tt in x["k"] and q.design["spreader"].get(tt) is None], "| k by design", [q.design["k"].get(tt) for q in ep.nodes])
        if a:
            n["LEAK5"] += 1
        if b:
            n["LEAK6"] += 1
        n["both"] += bool(a and b)
        if a or b:
            bad[t] = [k for k, x in (("LEAK5", a), ("LEAK6", b)) if x]
            print(f"\n{t} parent #{c['parent']} HINT{c['hint'].split(' (Quarters')[0].strip()[4:260]}")
            for s in a:
                print("   5|", s[:420])
            for s, v, tt, ref in b:
                print(f"   6|{v} {tt} at {ref}|", s[:420])
    print("\nturns", len(used), "failed", len(bad), dict(n))
    keep, rm = [], collections.Counter()
    kinds = collections.Counter()
    for e in P:
        if not e.get("chain"):
            keep.append(e)
            continue
        ok = [g for g in e["chain"] if not any(t in bad for t in g["tids"])]
        for g in e["chain"]:
            r = {x for t in g["tids"] for x in bad.get(t, [])}
            if r:
                rm["trajectories " + "+".join(sorted(r))] += 1
        if not ok:
            r = {x for g in e["chain"] for t in g["tids"] for x in bad.get(t, [])}
            rm["entries " + "+".join(sorted(r))] += 1
            continue
        keep.append(dict(e, chain=ok))
        kinds[e["start_kind"]] += 1
    K = [e for e in keep if e.get("chain")]
    C = lambda it: dict(sorted(collections.Counter(it).items()))     # noqa: E731
    rep = {"turns": len(used), "turns_failed": len(bad), "turns_by_rule": dict(n), "removed": dict(rm), "entries_before": sum(1 for e in P if e.get("chain")),
           "entries": len(K), "entries_by_kind": dict(kinds), "entries_by_L": C(e["chain"][0]["L"] for e in K),
           "s0_by_L": C(e["chain"][0]["L"] for e in K if e["start_kind"] == "s0"), "trajectories": sum(len(e["chain"]) for e in K),
           "turns_left": len({t for e in K for g in e["chain"] for t in g["tids"]}), "boards": len({e["problem_id"] for e in K}),
           "roots_with_any": len({e["root_prefix"] for e in K}), "failed_turns": bad}
    print(json.dumps({k: v for k, v in rep.items() if k != "failed_turns"}))
    if out == "-":
        return
    tmp = out + ".tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp + "/chains")
    os.makedirs(tmp + "/states")
    with open(f"{tmp}/pool.jsonl", "w", encoding="utf-8") as f:
        for e in keep:
            f.write(json.dumps(e) + "\n")
    for e in K:
        for g in e["chain"]:
            shutil.copyfile(f"{pool}/{g['file']}", f"{tmp}/{g['file']}")
        if not os.path.isabs(e["log"]):
            shutil.copyfile(f"{pool}/{e['log']}", f"{tmp}/{e['log']}")
    for f in ("fixed_27b.jsonl", "ref_lp.npy", "ref_lp_index.json", "chain_report.json"):
        shutil.copyfile(f"{pool}/{f}", f"{tmp}/{f}")
    json.dump(rep, open(f"{tmp}/refilter_report.json", "w"), indent=1)
    os.system(f"cd {tmp} && sha1sum pool.jsonl fixed_27b.jsonl ref_lp.npy ref_lp_index.json > POOL_SHA1.txt && cat chains/*.json | sha1sum > CHAINS_SHA1.txt && cat states/*.jsonl | sha1sum >> CHAINS_SHA1.txt")
    os.rename(tmp, out)


if __name__ == "__main__":
    main()
