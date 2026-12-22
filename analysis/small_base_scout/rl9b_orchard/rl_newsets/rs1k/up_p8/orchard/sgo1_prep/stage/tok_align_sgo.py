"""tok_align_sgo.py POOL STUDENT_TOK TEACHER_TOK [N_PER_CELL]: under the harness Python (python_pinned), the 9B render P
and the 27B render x_T of the first decision of real pool states (every cell, both halves), as the stage opens them
(dopt_rl.harness_worker op_open with an sgo1 info, the agent loop's meta), compared token by token
(STAGE13_GEMINI_v2.md 3.2 item 3). Prints one JSON line per state and a summary line; the ids of '</think>',
'<think>\\n' and '<|im_end|>' in both tokenizers; and teacher_worker.align's case on each state with a reply that
starts after the 9B prompt (y = '<think>\\n' when the 9B prompt does not end with it, else empty).
Exit 0 when every state aligns (align != None) and every id agrees in both tokenizers."""
import json
import os
import sys
from collections import Counter

pool, stok, ttok = sys.argv[1], sys.argv[2], sys.argv[3]
NPC = int(sys.argv[4]) if len(sys.argv) > 4 else 4
os.environ["DOPT_SGO_TEACHER_TOK"] = ttok
from dopt_rl import harness_worker as hw            # noqa: E402
from dopt_rl import teacher_worker as tw            # noqa: E402
from dopt.context import TEMPLATE_KWARGS            # noqa: E402

hw.require_format_v2()
hw.TOK = hw.load_tokenizer(stok)
hw.CLOSE_IDS = [int(x) for x in hw.TOK.encode(hw.CLOSE_TEXT, add_special_tokens=False)]
hw.N_CLOSE = len(hw.CLOSE_IDS)
TT = hw.load_tokenizer(ttok)
S = hw.TOK


def ids(tok):
    return {"stop": tok.convert_tokens_to_ids("</think>"), "think_open": tok.encode("<think>\n", add_special_tokens=False),
            "im_end": tok.convert_tokens_to_ids("<|im_end|>"), "eos": tok.eos_token_id}


iS, iT = ids(S), ids(TT)
print(json.dumps({"ids_student": iS, "ids_teacher": iT, "same": iS == iT}), flush=True)
H_CELL = {"T4|improve": 4, "T4|repair": 4, "T1pub|improve": 4, "T1pub|repair": 6}
REWARD_CELL = {"T4|improve": "log_ratio", "T4|repair": "rs1k", "T1pub|repair": "fcr1x", "T1pub|improve": "log_ratio"}
root = os.path.dirname(os.path.abspath(pool))
ents = [json.loads(l) for l in open(pool, encoding="utf-8") if l.strip()]
pick = Counter()
meta = {"kind": "llm", "actor_id": "b1_learner", "model": "b1_learner", "checkpoint": "global_step_0",
        "sampling": {"temperature": 1.0, "top_p": 1.0, "top_k": -1, "min_p": 0.0, "repetition_penalty": 1.0},
        "answer_cap": 1024, "max_model_len": hw.MAX_MODEL_LEN, "think_mode": "forced_close_kshot3_single_request",
        "close_text": hw.CLOSE_TEXT, "render": "apply_chat_template", "chat_template_kwargs": dict(TEMPLATE_KWARGS)}
cases, bad, n = Counter(), 0, 0
for e in ents:
    k = (e["cell"], e["half"])
    if pick[k] >= NPC:
        continue
    pick[k] += 1
    if not os.path.isabs(e["log"]):
        e["log"] = os.path.join(root, e["log"])
    info = dict(e)
    info.update({"window": max(1, min(H_CELL[e["cell"]], int(e["remaining"]))), "reward_fn": REWARD_CELL[e["cell"]],
                 "value_fn": "sgo1", "sgo": {"cell": e["cell"], "half": e["half"], "R_T": float(e["R_T"]),
                                            "D_T": float(e["D_T"]), "sv": e.get("sv")}})
    key = f"walk_{n}"
    try:
        r = hw.op_open({"key": key, "info": info, "meta": meta, "k_calls": 2, "k_dec_max": 3, "answer_cap": 1024})
    except Exception as ex:                          # noqa: BLE001
        print(json.dumps({"prefix_id": e["prefix_id"], "cell": e["cell"], "error": repr(ex)[:400]}), flush=True)
        bad += 1
        continue
    hw.SESS.pop(key, None)
    P = (r.get("next") or {}).get("P")
    xT = r.get("x_T")
    if r.get("mismatch") or P is None or xT is None:
        print(json.dumps({"prefix_id": e["prefix_id"], "cell": e["cell"], "no_prompt": r.get("mismatch") or (r.get("next") or {}).get("why")}), flush=True)
        bad += 1
        continue
    n += 1
    d = next((i for i, (a, b) in enumerate(zip(P, xT)) if a != b), None)
    if d is None and len(P) != len(xT):
        d = min(len(P), len(xT))
    to = iS["think_open"]
    y = [] if P[-len(to):] == to else list(to)
    al = tw.align(P, xT, y + [iS["stop"]], to)
    case = "unscored" if al is None else ("same" if d is None else ("x_T+think_open" if len(al[0]) > len(xT) else
                                                                     ("y_trimmed" if al[2] else "differ_kept")))
    cases[case] += 1
    bad += al is None
    print(json.dumps({"prefix_id": e["prefix_id"], "cell": e["cell"], "half": e["half"], "len_S": len(P), "len_T": len(xT),
                      "first_diff": d, "case": case,
                      "S_from_diff": None if d is None else S.decode(P[max(0, d - 8):d + 24]),
                      "T_from_diff": None if d is None else TT.decode(xT[max(0, d - 8):d + 24]),
                      "S_tail": S.decode(P[-12:]), "T_tail": TT.decode(xT[-12:])}), flush=True)
print(json.dumps({"summary": {"states": n, "not_opened": bad, "cases": dict(cases), "per_cell": {f"{a}|{b}": v for (a, b), v in pick.items()}}}), flush=True)
sys.exit(0 if bad == 0 and iS == iT and n > 0 else 1)
