"""cbd1 Stream 3, step 2 (bundle python, harness_rs1 + impl on PYTHONPATH): self-breakthrough pairs (SFT_GEMINI.md 3.2
Stream 3 with Gates 1, 4, 5) from s3_extract.py's records.

Admission (per tau* record; the record itself already has G+ > 0, D = 0 and won its group, trainer.py _exr1_step):
  T3|improve    G+ > 0, D = 0, and a finished gain (amendment 6, Gate 2): Stream 1's oracle (beam_collect.oracle /
                start_value / _gain, imported unchanged) values the start and the session; the session's finished value
                beats the start's by beam_collect's rule (T3 2e-4 s_P)
  T4|improve    as T3 (finished gain by the A9 residual rule), and the session reaches a raw-feasible design of another
                class than the start incumbent's (t4val.class_key): a discrete class jump
  T1pub|repair  a crossing (G+ > 0) whose every row closed its think below 6,400 tokens, on a hard start: fewer than half of
                the group's sessions reach a raw-feasible design
  other cells   not in Stream 3
Gate 1  the tau* session log restores (Episode.from_log, no mismatch) on a split 'train' problem; its first own decision
        (index header.branch.at_decision) was solved and carries the extracted row's think length.
Gate 4  the first row's think closed naturally within L_cap(f) (cbd_lcap.py); it is M_RL-lineage text (no rewrite).
Gate 5  y- = the first own reply of a sibling session of the same group (same update, same uid) at the same prompt (equal
        context hash), whose session reached no raw-feasible new design (so its G+ = 0: every G+ term of the lineage needs
        a new raw-feasible design) and whose action differs from tau*'s; the lowest such session index. None: dropped.
Rows: x = the stored prompt ids of tau*'s first row (exact); y+ = its stored response ids and mask (exact); y- = the
sibling's logged reasoning and answer, tokenised with M_RL's tokenizer (think ids, then '</think>' or the forced close,
then the answer after tau*'s own leading whitespace tokens, then <|im_end|>). Duplicates (same prompt and same y+) are
kept once (the most recent run first).
usage: python s3_build.py RAW.jsonl LCAP.json TOKENIZER OUT_DIR
"""
import hashlib
import json
import os
import sys
import traceback
from collections import Counter

from cbd_common import answer_lead, fam_of, feas, side, span_tokens


def _restore(path, upto=None):
    from dopt.episode import Episode
    from dopt.families import make_env
    from dopt.replay import read_log
    recs = read_log(path)[0]
    env = make_env(recs[0]["problem"]["family"])
    ep, mism = Episode.from_log(recs, env, upto=upto, resolve=False)
    if mism:
        raise RuntimeError(f"replay mismatch {mism[:2]}")
    return ep, recs


def _slog(sd, uid, k):
    """A session's log: '<uid>__s<k>.jsonl' (pkb1 on), or the trajectory file '<uid>__s<k>t.jsonl' of exr1 (whose
    '__s<k>l<j>' files are look-ahead continuations, not sessions)."""
    for nm in (f"{uid}__s{k}.jsonl", f"{uid}__s{k}t.jsonl"):
        p = os.path.join(sd, nm)
        if os.path.exists(p):
            return p
    return None


def _fin_gain(args):
    """(start log, session log, n0, inc0 id, family) -> (gain, start value, session oracle) by Stream 1's oracle."""
    import beam_collect as BC
    sl, lp, n0, inc0, fam = args
    try:
        sref = BC.start_value({"state_log": sl})
        if sref.get("mode") != "basin":
            return None, sref, None
        es, _ = _restore(lp)
        o = BC.oracle(es, n0, inc0)
        return bool(o is not None and BC._gain(fam, "basin", sref, o)), sref, o
    except Exception:                                       # noqa: BLE001
        traceback.print_exc()
        return None, None, None


def main():
    raw, lcap_p, tokp, out = sys.argv[1:5]
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    pool = ProcessPoolExecutor(max_workers=int(os.environ.get("S3_PROCS", "8")), mp_context=mp.get_context("spawn"))
    os.makedirs(os.path.join(out, "tmp"), exist_ok=True)
    os.makedirs(out, exist_ok=True)
    from dopt.llm import load_tokenizer
    from dopt.context import CLOSE_TEXT
    tok = load_tokenizer(tokp)
    te = tok.convert_tokens_to_ids("</think>")
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    close_ids = tok.encode(CLOSE_TEXT, add_special_tokens=False)
    lcap = {f: v["L_cap"] for f, v in json.load(open(lcap_p))["families"].items()}
    why, kept, seen = Counter(), [], set()
    for line in open(raw):
        r = json.loads(line)
        cell = f"{r['family']}|{r['phase0']}"
        if cell not in ("T3|improve", "T4|improve", "T1pub|repair"):
            why[f"cell {cell}"] += 1
            continue
        if not (r["G"] > 0.0 and abs(r["D"]) <= 1e-12):
            why[f"{cell} G/D"] += 1
            continue
        try:
            sd = os.path.join(os.path.dirname(os.path.dirname(r["path"])), "rollouts_gpg", f"step{r['update']:05d}")
            lp = _slog(sd, r["uid"], r["sess"])
            if lp is None:
                why[f"{cell} gate1 no session log"] += 1
                continue
            from dopt.replay import read_log
            h = read_log(lp)[0][0]
            a = int((h.get("branch") or {}).get("at_decision") or 0)
            ep, recs = _restore(lp)
            if ep.problem.get("split") != "train":
                why[f"{cell} gate1 split"] += 1
                continue
            ep0, _ = _restore(lp, a)
            n0 = len(ep0.nodes)
            inc0 = ep0.incumbent()
            decs = [x for x in recs if x.get("type") == "decision"]
            d = decs[a] if len(decs) > a else None
            if d is None or (d.get("outcome") or {}).get("kind") != "solve" or \
                    int((d.get("reply") or {}).get("think_tokens") or -1) != int(r["think_tokens"] or -2):
                why[f"{cell} gate1 first decision"] += 1
                continue
            fam = fam_of(ep.problem)
            new = ep.nodes[n0:]
            fin_args = None
            if cell in ("T3|improve", "T4|improve"):
                if inc0 is None:
                    why[f"{cell} start without incumbent"] += 1
                    continue
                sl = os.path.join(out, "tmp", f"{r['run']}_{r['uid']}_{r['sess']}.jsonl")
                ep0.write(sl)
                fin_args = (sl, lp, n0, inc0.id, fam)      # valued after the cheap gates, in parallel
            if cell == "T4|improve":
                from dopt_rl import t4val
                c0 = t4val.class_key(inc0.design) if inc0 is not None else None
                if not any(feas(n) and t4val.class_key(n.design) != c0 for n in new):
                    why[f"{cell} no class jump"] += 1
                    continue
            # siblings
            sibs = []
            for k in range(0, 64):
                if k == r["sess"]:
                    continue
                sp = _slog(sd, r["uid"], k)
                if sp is None:
                    continue
                es, srecs = _restore(sp)
                sdecs = [x for x in srecs if x.get("type") == "decision"]
                sibs.append((k, es, sdecs))
            if cell == "T1pub|repair":
                if not all(t is not None and t < 6400 and e == "closed" for t, e in r["rows_think"]):
                    why[f"{cell} not clean (think >= 6400 or not closed)"] += 1
                    continue
                n_x = 1 + sum(1 for _, es, _ in sibs if any(feas(n) for n in es.nodes[n0:]))
                if not n_x < (len(sibs) + 1) / 2.0:
                    why[f"{cell} not a hard start"] += 1
                    continue
            # Gate 4
            cap = lcap.get(fam, 6400)
            if r["think_end"] != "closed" or int(r["think_tokens"]) > cap:
                why[f"{cell} gate4 think over L_cap {cap} or not closed"] += 1
                continue
            # Gate 5
            h_x = (d.get("context") or {}).get("hash")
            neg = None
            for k, es, sdecs in sibs:
                if len(sdecs) <= a:
                    continue
                sd_ = sdecs[a]
                if (sd_.get("context") or {}).get("hash") != h_x or not sd_.get("reply"):
                    continue
                if any(feas(n) for n in es.nodes[n0:]):
                    continue
                if ((sd_.get("outcome") or {}).get("action_text") or "") == ((d.get("outcome") or {}).get("action_text") or ""):
                    continue
                neg = (k, sd_)
                break
            if neg is None:
                why[f"{cell} gate5 no G+ = 0 sibling at the same prompt"] += 1
                continue
            rid = r["resp_ids"]
            msk = r["resp_mask"]
            if te not in rid:
                why[f"{cell} y+ without </think>"] += 1
                continue
            z_len = rid.index(te) + 1
            pos = {"ids": rid, "mask": msk, "z_len": z_len}
            lead = answer_lead(rid, z_len, tok)
            rp = neg[1]["reply"]
            th_ids = tok.encode(rp.get("reasoning") or "", add_special_tokens=False)
            ans_ids = lead + tok.encode(rp.get("answer") or "", add_special_tokens=False) + [im_end]
            negs = side(th_ids, rp.get("think_end") == "closed", close_ids, te, ans_ids)
            key = hashlib.sha1(json.dumps([r["prompt_ids"], rid]).encode()).hexdigest()
            if key in seen:
                why[f"{cell} duplicate"] += 1
                continue
            seen.add(key)
            zp, ap = span_tokens(pos)
            zn, an = span_tokens(negs)
            if min(zp, ap, zn, an) <= 0:
                why[f"{cell} empty span"] += 1
                continue
            kept.append({"pair_id": f"s3|{r['run']}|{r['uid']}|{r['sess']}", "stream": "s3", "family": fam, "cell": cell,
                         "phase": "crossing" if cell.endswith("repair") else "basin",
                         "source": {"run": r["run"], "update": r["update"], "uid": r["uid"], "sess": r["sess"],
                                    "neg_sess": neg[0], "G": r["G"], "ctx_hash": h_x,
                                    "pos_action": (d.get("outcome") or {}).get("action_text"),
                                    "neg_action": (neg[1].get("outcome") or {}).get("action_text"),
                                    "neg_think_end": rp.get("think_end"), "neg_think_tokens": rp.get("think_tokens"),
                                    "finished": None},
                         "_fin_args": fin_args,
                         "prompt_ids": r["prompt_ids"], "pos": pos, "neg": negs, "a_plus": ap})
        except Exception:                                   # noqa: BLE001
            why[f"{cell} error"] += 1
            print("ERROR", r.get("path"), traceback.format_exc()[-600:], flush=True)
    # finished gain (amendment 6) on the T3 / T4 improve pairs that passed the other gates
    todo = [k for k in kept if k["_fin_args"] is not None]
    res = list(pool.map(_fin_gain, [k["_fin_args"] for k in todo]))
    drop = set()
    for k, (g, sref, o) in zip(todo, res):
        if g is None:
            why[f"{k['cell']} not valued (start mode {None if sref is None else sref.get('mode')})"] += 1
            drop.add(k["pair_id"])
        elif not g:
            why[f"{k['cell']} no finished gain"] += 1
            drop.add(k["pair_id"])
        else:
            k["source"]["finished"] = {"start": sref.get("value"), "session": o.get("value")}
    kept = [k for k in kept if k["pair_id"] not in drop]
    for k in kept:
        k.pop("_fin_args", None)
        why[f"{k['cell']} kept"] += 1
    with open(os.path.join(out, "pairs_s3.jsonl.tmp"), "w") as f:
        for k in kept:
            f.write(json.dumps(k) + "\n")
    os.replace(os.path.join(out, "pairs_s3.jsonl.tmp"), os.path.join(out, "pairs_s3.jsonl"))
    json.dump(dict(sorted(why.items())), open(os.path.join(out, "counts_s3.json"), "w"), indent=1)
    for k, v in sorted(why.items()):
        print(k, v)


if __name__ == "__main__":
    main()
