"""Job 4 (review 12-29, TASKS_round4.md): the 24 T4 training boards of pool_pkb1 by the written composition rule
(REV16_ORDER.md:22, ATTACK_rev16_t4pool.md section 2.5): all m zone2/n7 member boards (m = 6) plus the first m boards in
ascending index order for each of n = 4, 5, 6.

Records:
  - v4.2 boards: the v4.2 train record as stored (t4r2/v42_final/train.jsonl, sha256 40412460...), labels ordinary / better
    from the v4.2 label rule (v42_labels.py).
  - boards admitted at stage 6: the record carried by every pool_pkb1 episode header of the board (all headers equal;
    relabel.built "pkb1 stage 6 (12-17): reading0 solved on rev2; no better label"). For running only, `better` is set to
    a copy of `ordinary` and relabel.job4_better = "pending"; episodes never read witnesses_private, and every table is
    rescored on the final label file.
usage: python build_boards.py V42_TRAIN ADDED9_HEADERS OUT_RUN.jsonl OUT_BOARDS.json
"""
import copy, hashlib, json, sys

N7 = ["0071", "0083", "0088", "0100", "0104", "0107"]
POOL = {  # pool_pkb1 T4 boards by component count, ascending index (Orchard pool_pkb1/pool.jsonl, 12-29 read)
    4: "0000 0005 0013 0016 0017 0021 0029 0039 0041 0046 0059 0062 0065 0067 0078 0086 0093 0099 0109 0110 0113 0115",
    5: "0004 0011 0019 0026 0030 0036 0037 0043 0047 0052 0054 0061 0063 0064 0074 0081 0085 0094 0096 0098 0101 0103 0106 0111 0112",
    6: "0003 0006 0007 0009 0012 0020 0022 0023 0027 0028 0032 0033 0034 0035 0038 0042 0045 0049 0050 0053 0055 0056 0066 0072 0073 0075 0076 0077 0079 0080 0082 0090 0102 0105 0119",
    7: " ".join(N7)}
m = len(POOL[7].split())
assert m == 6 and [len(POOL[n].split()) for n in (4, 5, 6, 7)] == [22, 25, 35, 6]
pick = {n: sorted(POOL[n].split())[:m] for n in (4, 5, 6, 7)}

v42 = {json.loads(l)["problem_id"]: json.loads(l) for l in open(sys.argv[1], encoding="utf-8") if l.strip()}
add = {json.loads(l)["problem_id"]: json.loads(l) for l in open(sys.argv[2], encoding="utf-8") if l.strip()}
out, boards = [], {}
for n in (4, 5, 6, 7):
    for b in pick[n]:
        pid = "T4_board_" + b
        if pid in v42:
            r = copy.deepcopy(v42[pid]); src = "v4.2 train record (v42_final/train.jsonl); better = v4.2 label"
        else:
            r = copy.deepcopy(add[pid])
            assert "better" not in r["witnesses_private"] and "no better label" in r["relabel"]["built"]
            r["witnesses_private"]["better"] = copy.deepcopy(r["witnesses_private"]["ordinary"])
            r["relabel"]["job4_better"] = "pending: copy of ordinary for running only; rescored on the final label file"
            src = "stage-6 record (pool_pkb1 episode header); better pending"
        assert int(r["group_id"].split("/n")[1]) == n, (pid, r["group_id"])
        out.append(r)
        boards[pid] = {"n": n, "group": r["group_id"], "start": r["start"], "source": src,
                       "ordinary": r["witnesses_private"]["ordinary"]["objective"],
                       "better": None if "pending" in src else r["witnesses_private"]["better"]["objective"]}
with open(sys.argv[3], "w", encoding="utf-8") as f:
    for r in out:
        f.write(json.dumps(r) + "\n")
json.dump({"m": m, "boards": boards, "sha256_v42_train": hashlib.sha256(open(sys.argv[1], "rb").read()).hexdigest(),
           "sha256_added9": hashlib.sha256(open(sys.argv[2], "rb").read()).hexdigest(),
           "sha256_run_file": hashlib.sha256(open(sys.argv[3], "rb").read()).hexdigest()},
          open(sys.argv[4], "w"), indent=1)
print(len(out), "boards;", sum(1 for v in boards.values() if v["better"] is None), "pending better")
