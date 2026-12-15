"""rs1k2 = rs1k (stage 98: rs1 with KL 0.05 to its start) from a different start (decision 12-14 evening): t4d1c step 38
merged on cs3 with a fresh LoRA on top. The run's files, made from the installed rs1k files by exact replacements (each
asserted), written to rs1_prep/up_k2/out. Nothing is installed here; install_k2.sh does that. Reads only: stages 98 and
99, rs1_prep/{eval_rs1k.sh, readouts_rs1k.sh, START_rs1k.env}, merged_t4d1c38 (made before this by merge_sft_adapter.py,
log rs1_prep/up_k2/merge_t4d1c38.log), merged_run3."""
import hashlib, json, os
W = "/project/community/wxu2"; R9 = W + "/dopt_b1_9b"; P = R9 + "/rs1_prep"; ST = W + "/dopt_sft/stages"
OUT = P + "/up_k2/out"
assert not os.path.exists(OUT), OUT + " exists"
os.makedirs(OUT)
ASHA = "2df093e33c6575187c29c22d3bc786d553da9800"
M = R9 + "/merged_t4d1c38"; REF2 = R9 + "/t4d1c2_eval/meas/runs/sft/episodes_T4/t4d1c_qwen35_9b_g38"


def rd(p):
    s = open(p, newline="").read()
    assert "\r" not in s, p
    return s


def rep(s, a, b, n=1):
    assert (s.count(a) >= 1) if n is None else (s.count(a) == n), (a, s.count(a), n)
    return s.replace(a, b)


def wr(path, s):
    assert "\r" not in s
    open(path, "w", newline="").write(s)
    print("wrote", os.path.relpath(path, OUT), len(s))


def sha1(p):
    h = hashlib.sha1()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


# ---- the start weights: t4d1c step 38 merged on cs3 (a stored merged directory with MERGE.json, as cs3 itself is)
mj = json.load(open(M + "/MERGE.json"))
assert mj["adapter_sha1"] == ASHA and mj["adapter"] == R9 + "/t4d1c2_eval/adapter_step38" and mj["base"] == R9 + "/merged_run3", mj
assert mj["modules_merged"] == 248 and (mj["r"], mj["lora_alpha"], mj["scale"]) == (64, 128.0, 2.0), mj
names = sorted(os.listdir(M)); base = sorted(os.listdir(R9 + "/merged_run3"))
assert names == base and len(mj["shards"]) == 4, (names, base)
lines = []
for n in names:
    if n in mj["shards"]:
        assert os.path.getsize(M + "/" + n) == os.path.getsize(R9 + "/merged_run3/" + n), n
        h = mj["shards"][n]          # sha1 of the written shard, taken by merge_sft_adapter.py
    else:
        h = sha1(M + "/" + n)
        assert n == "MERGE.json" or h == sha1(R9 + "/merged_run3/" + n), n
    lines.append("%s  ./%s\n" % (h, n))
assert len(lines) == 17
wr(OUT + "/merged_t4d1c38.SHA1SUMS", "".join(lines))

# ---- the start file: START_rs1k.env's form; the stored held-out reference folders stay cs3's
old = rd(P + "/START_rs1k.env")
refs = [l for l in old.splitlines() if l.startswith("START_REF_")]
assert len(refs) == 3 and all("/start_ref/cs3/" in l for l in refs), refs
for l in refs:
    d = l.split("=", 1)[1]
    assert len([f for f in os.listdir(d) if f.endswith(".jsonl")]) >= 3, d
wr(OUT + "/START_rs1k2.env",
   "# rs1k2 start = t4d1c step 38 (T4 discrete-choice RL from cs3; adapter sha1 2df093e33c65...) merged on cs3 (merged_run3,\n"
   "# 248 modules) + fresh LoRA; the KL reference pass is this merged model\n"
   "START_MODEL=%s\n"
   "# for stage 98b: the start's name; the stored held-out reference episodes are cs3's (copies made by install_eval_rs1.sh)\n"
   "START_NAME=t4d1cg38\nREF_NAME=cs3\n%s\n" % (M, "\n".join(refs)))
eps = sorted(f for f in os.listdir(REF2) if f.endswith(".jsonl"))
assert len(eps) == 30 and eps == sorted(f for f in os.listdir(P + "/start_ref/cs3/T4") if f.endswith(".jsonl")), len(eps)
wr(OUT + "/REF2_rs1k2.env",
   "# second T4 reference of rs1k2's readouts: the 30 stored held-out T4 episodes of t4d1c step 38 = the run's start (stage\n"
   "# 97; rs1_prep/measure_orch_rs1.sh on rs1_prep/heldout/T4.jsonl, seeds 0-2, as stage 98b measures)\n"
   "START_NAME=t4d1cg38\nREF_NAME=t4d1cg38\nSTART_REF_T4=%s\n" % REF2)

# ---- stage 98a = stage 98 on the new run directory and start file
s = rd(ST + "/98_rs1k_9b.sh")
s = rep(s, "#!/bin/bash\n", "#!/bin/bash\n"
        "# 98a_rs1k2_9b = stage 98 (rs1k, header below) run again from a different start (decision 12-14 evening): t4d1c step 38\n"
        "# (T4 discrete-choice RL from cs3; held-out T4 stage reading .669 against cs3 .616) merged on cs3, with a fresh LoRA on\n"
        "# top, so the KL 0.05 reference pass is the t4d1c-38 model. Differences from 98, nothing else:\n"
        "#   start    $P/START_rs1k2.env: START_MODEL = $R9/merged_t4d1c38, a stored merged directory (merge_sft_adapter.py at\n"
        "#            install: adapter t4d1c2_eval/adapter_step38, sha1 2df093e33c65, on merged_run3, 248 modules; MERGE.json,\n"
        "#            merged_t4d1c38.SHA1SUMS checked on the first start of each chain job); the stored held-out reference\n"
        "#            folders stay cs3's\n"
        "#   run dir  $R9/rs1k2 (fresh LoRA, optimizer and sampler; adv_scale.json seeded from the same seed file); Drive\n"
        "#            gdrive:dopt_backup/orchard/project/dopt_b1_9b/rs1k2\n"
        "# Same code tree impl_rs1k, pool_rs1, harness_rs1, T1pub stack, SPEC.env, draw (T1pub 103 / T3 14 / T4 11), 2-call\n"
        "# window, estimator c, lr 1e-5, LoRA r64 / a128, KL 0.05 low_var_kl, progress rule (window 6), STOP_REQUEST stop,\n"
        "# checkpoint every update with its Drive backup. Held-out: 98b_evalrs1k2_9b.\n"
        "# Stop: the progress rule, or touch dopt_b1_9b/rs1k2/STOP_REQUEST.\n")
s = rep(s, "\nRUN=$R9/rs1k\n", "\nRUN=$R9/rs1k2\n")
s = rep(s, "\nME=98_rs1k_9b\n", "\nME=98a_rs1k2_9b\n")
s = rep(s, "\nST=$P/START_rs1k.env\n", "\nST=$P/START_rs1k2.env\n")
s = rep(s, "(the cs3 start file, written at install)", "(the t4d1c-38 start file, written at install)")
code = s.split("set -uo pipefail", 1)[1]
assert "$R9/rs1k\n" not in code and "98_rs1k" not in code and "START_rs1k.env" not in code and "IMPL=$R9/impl_rs1k\n" in code
wr(OUT + "/98a_rs1k2_9b.sh", s)


def k2(s):
    return rep(s.replace("rs1k", "rs1k2"), "RS1K_EVAL", "RS1K2_EVAL", 1)


# ---- eval_rs1k2.sh: the run, its eval directory and the arm names; the reference's name; the second T4 reference
s = k2(rd(P + "/eval_rs1k.sh"))
s = rep(s, "99_evalrs1k2_9b.sh", "98b_evalrs1k2_9b.sh", None)
s = rep(s, "as stage 98\n", "as stage 98a\n")
s = rep(s, "for rs1k2 (rs1 with KL 0.05 to cs3):", "for rs1k2 (rs1k from the t4d1c step 38 start):")
s = rep(s, "#!/bin/bash\n", "#!/bin/bash\n"
        "# eval_rs1k2.sh = eval_rs1k.sh (header below) for rs1k2: run dir dopt_b1_9b/rs1k2, output dopt_b1_9b/rs1k2_eval, arm\n"
        "# rs1k2_qwen35_9b_g<N>, merged on the run's start (merged_t4d1c38). The stored reference episodes are cs3's (REF_NAME\n"
        "# in rs1k2/START_USED.env; tables pair3_rs1k2_vs_cs3_<F>); T4 is also paired with the stored episodes of the start\n"
        "# (rs1_prep/REF2_rs1k2.env: t4d1c step 38, table pair3_rs1k2_vs_t4d1cg38_T4) by a second call of readouts_rs1k2.sh.\n"
        "# t4d1c step 38 has no stored held-out T1pub / T3 episodes and none are measured here.\n")
s = rep(s, "unset START_MODEL START_ADAPTER START_ADAPTER_SHA1 START_NAME START_REF_T1pub START_REF_T4 START_REF_T3\n",
        "unset START_MODEL START_ADAPTER START_ADAPTER_SHA1 START_NAME REF_NAME START_REF_T1pub START_REF_T4 START_REF_T3\n")
s = rep(s, "START_NAME=${START_NAME:-start}\n", "START_NAME=${START_NAME:-start}\nREF_NAME=${REF_NAME:-$START_NAME}\n")
s = rep(s, "($START_MODEL); start-model episodes: stored for '", "($START_MODEL); reference episodes ('$REF_NAME'): stored for '")
anchor = 'bash $P/readouts_rs1k2.sh > $EVD/logs/readouts_rs1k2.log 2>&1\n'
assert s.count(anchor) == 1
i = s.index(anchor) + len(anchor); j = s.index("\n", i) + 1
assert s[i:j].startswith('log "readouts_rs1k2.sh rc=$? ('), s[i:j]
s = s[:j] + (
    'if [ -s $P/REF2_rs1k2.env ]; then   # T4 again, against the stored held-out episodes of the run\'s start (t4d1c step 38)\n'
    '  N=$N ARM=$ARM SARM=$SARM FAMS="T4" START_ENV=$P/REF2_rs1k2.env bash $P/readouts_rs1k2.sh > $EVD/logs/readouts_rs1k2_ref2.log 2>&1\n'
    '  log "readouts_rs1k2.sh (T4 against the start\'s stored episodes) rc=$? ($(grep -E "TABLE" $EVD/logs/readouts_rs1k2_ref2.log | tail -2 | tr "\\n" " " | cut -c1-300))"\n'
    'fi\n') + s[j:]
assert "RUN=$R9/rs1k2;" in s and "EVD=${RS1K2_EVAL:-$R9/rs1k2_eval}" in s and "MEAS=$P/measure_orch_rs1.sh\n" in s
assert "ARM=rs1k2_qwen35_9b_g$N" in s and "rs1k2k" not in s and "rs1k22" not in s
wr(OUT + "/eval_rs1k2.sh", s)

# ---- readouts_rs1k2.sh: the reference's name (REF_NAME of the start file, else START_NAME) in titles and table names
s = k2(rd(P + "/readouts_rs1k.sh"))
s = rep(s, "(stage 99,", "(stage 98b,")
s = rep(s, "stage 99\n", "stage 98b\n")
s = rep(s, "#!/bin/bash\n", "#!/bin/bash\n"
        "# readouts_rs1k2.sh = readouts_rs1k.sh (header below) for rs1k2: episodes of dopt_b1_9b/rs1k2_eval. The reference is\n"
        "# named by REF_NAME of the start file (cs3: its stored episodes; the run's start is t4d1c step 38), and the tables\n"
        "# carry that name: rs1k2_eval/tables/{readout_rs1k2_<F>, readout_<REF>_<F>, pair_rs1k2_<REF>_<F>,\n"
        "# pair3_rs1k2_vs_<REF>_<F>}. START_ENV=<file> FAMS=T4 gives a second reference (rs1_prep/REF2_rs1k2.env).\n")
s = rep(s, "unset START_NAME START_REF_T1pub START_REF_T4 START_REF_T3\n", "unset START_NAME REF_NAME START_REF_T1pub START_REF_T4 START_REF_T3\n")
s = rep(s, "$START_NAME (the rs1k2 start) on $D", "$START_NAME (reference of rs1k2) on $D")
s = rep(s, "$START_NAME", "$REF", 4)
s = rep(s, "START_NAME=${START_NAME:-start}\n", "START_NAME=${START_NAME:-start}; REF=${REF_NAME:-$START_NAME}\n")
s = rep(s, "readout_start_$F", "readout_${REF}_$F", 2)
s = rep(s, "pair_rs1k2_start_$F", "pair_rs1k2_${REF}_$F", 2)
s = rep(s, "pair3_rs1k2_vs_start_$F", "pair3_rs1k2_vs_${REF}_$F", 3)
code = s.split("set -uo pipefail", 1)[1]
assert "RUN=$R9/rs1k2;" in s and "EVD=${RS1K2_EVAL:-$R9/rs1k2_eval}" in s and "H=$R9/harness_rs1;" in s and "P=$R9/rs1_prep;" in s
assert "_start_$F" not in code and code.count("$START_NAME") == 1 and "rs1k22" not in s
wr(OUT + "/readouts_rs1k2.sh", s)

# ---- stage 98b = stage 99 on the new run
s = rd(ST + "/99_evalrs1k_9b.sh")
s = rep(s, "eval_rs1k.sh", "eval_rs1k2.sh", None)
s = rep(s, "readouts_rs1k.sh", "readouts_rs1k2.sh", None)
s = rep(s, "rs1k_eval", "rs1k2_eval", None)
s = rep(s, "$R9/rs1k/DONE", "$R9/rs1k2/DONE", 2)
s = rep(s, "rs1k/DONE missing", "rs1k2/DONE missing", 1)
s = rep(s, "stage 98 has not stopped", "stage 98a has not stopped", 1)
s = rep(s, "ME=99_evalrs1k_9b\n", "ME=98b_evalrs1k2_9b\n", 1)
s = rep(s, "MD5SUMS_evalk", "MD5SUMS_evalk2", None)
s = rep(s, "#!/bin/bash\n", "#!/bin/bash\n"
        "# 98b_evalrs1k2_9b = stage 99 (header below) for rs1k2 (98a_rs1k2_9b: rs1k from the t4d1c step 38 start): the checkpoint\n"
        "# the run stops at, by rs1_prep/eval_rs1k2.sh, output dopt_b1_9b/rs1k2_eval, held-out T1pub / T4 / T3 paired with cs3's\n"
        "# stored episodes (rs1_prep/start_ref/cs3) and T4 also with t4d1c step 38's (rs1_prep/REF2_rs1k2.env); file list\n"
        "# MD5SUMS_evalk2. Stop: touch dopt_b1_9b/rs1k2_eval/STOP.\n")
code = s.split("set -uo pipefail", 1)[1]
assert "rs1k_eval" not in code and "eval_rs1k.sh" not in code and "/rs1k/" not in code and "99_" not in code and "MD5SUMS_evalk " not in code
wr(OUT + "/98b_evalrs1k2_9b.sh", s)
print("built in", OUT)
