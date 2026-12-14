"""rs1k = rs1 with a KL term of 0.05 to its start model cs3 (decision 12-14): the run's files, made from the installed
rs1 files by exact replacements (each asserted), written to rs1_prep/up_k/out. Nothing is installed here; install_k.sh
does that. Reads only: impl_rs1, impl_t4d1/dopt_rl/trainer.py, stages 87 and 88, rs1_prep/{eval_rs1.sh, readouts_rs1.sh},
rs1/START_USED.env."""
import hashlib, os, shutil
W = "/project/community/wxu2"; R9 = W + "/dopt_b1_9b"; P = R9 + "/rs1_prep"; ST = W + "/dopt_sft/stages"
OUT = P + "/up_k/out"
SRC = R9 + "/impl_rs1"; T4 = R9 + "/impl_t4d1"; DST = OUT + "/impl_rs1k"
assert not os.path.exists(OUT), OUT + " exists"
os.makedirs(DST)


def rd(p):
    s = open(p, newline="").read()
    assert "\r" not in s, p
    return s


def rep(s, a, b, n=1):
    assert (s.count(a) >= 1) if n is None else (s.count(a) == n), (a, s.count(a), n)
    return s.replace(a, b)


def wr(path, s):
    assert "\r" not in s
    os.makedirs(os.path.dirname(path), exist_ok=True)
    open(path, "w", newline="").write(s)
    print("wrote", os.path.relpath(path, OUT), len(s))


def md5(p):
    return hashlib.md5(open(p, "rb").read()).hexdigest()


# ---- the code tree: impl_rs1's listed files byte for byte, then trainer.py and configs/b1_9b.yaml
names = [l.split(" *", 1)[1] for l in rd(SRC + "/MD5SUMS").splitlines() if l.strip()]
assert len(names) == 20, names
for l in rd(SRC + "/MD5SUMS").splitlines():
    h, n = l.split(" *", 1)
    assert md5(os.path.join(SRC, n)) == h, n
    os.makedirs(os.path.dirname(os.path.join(DST, n)), exist_ok=True)
    shutil.copyfile(os.path.join(SRC, n), os.path.join(DST, n))

# trainer.py: impl_t4d1's _compute_ref_log_prob override (itself impl_cap5fv2's), unchanged, before _update_actor
t4 = rd(T4 + "/dopt_rl/trainer.py")
A = "    def _compute_ref_log_prob(self, batch: KVBatchMeta, metrics: dict) -> KVBatchMeta:\n"
B = "    def _update_actor(self, batch: KVBatchMeta, metrics: dict) -> KVBatchMeta:\n"
assert t4.count(A) == 1 and t4.count(B) == 1
a, b = t4.index(A), t4.index(B)
assert a < b
method = t4[a:b]
assert method.endswith("        return super()._compute_ref_log_prob(batch, metrics)\n\n") and method.count("\n") == 20, method
tr = rd(SRC + "/dopt_rl/trainer.py")
assert "_compute_ref_log_prob" not in tr and tr.count(B) == 1
for need in ("\nimport time\n", "from transfer_queue import KVBatchMeta\n", "logger = "):
    assert need in tr, need
new = tr.replace(B, method + B)
assert new.replace(method, "") == tr and method in new
wr(DST + "/dopt_rl/trainer.py", new)

# configs/b1_9b.yaml: the three KL lines of impl_t4d1's config; every other key rs1's
y = rd(SRC + "/configs/b1_9b.yaml")
ty = rd(T4 + "/configs/b1_9b_t4d1.yaml")
for l in ("    use_kl_loss: true ", "    kl_loss_coef: 0.05 ", "    kl_loss_type: low_var_kl\n"):
    assert ty.count(l) == 1, l
old = "    use_kl_loss: false            # KL reference under LoRA = base without adapter (v1/trainer_base.py:235-238); not used\n"
y2 = rep(y, old,
         "    use_kl_loss: true             # rs1k: KL to the start; reference under LoRA = model.path without the adapter (v1/trainer_base.py:235-238) = cs3 (merged_run3)\n"
         "    kl_loss_coef: 0.05            # rs1k (decision 12-14): t4d1c's value (run2k's)\n"
         "    kl_loss_type: low_var_kl\n")
head = ("# 9B RL rs1k = rs1 (header below) with a KL term of 0.05 to its start model cs3 (decision 12-14: rs1 was stopped at\n"
        "# update 8 when the share of replies at the 8,000-token think budget rose from .038 to .195 with KL 0; t4d1c with KL\n"
        "# 0.05 to its start stayed at .006-.016 over 18 updates). Installed on Orchard as dopt_b1_9b/impl_rs1k/configs/b1_9b.yaml;\n"
        "# run dir dopt_b1_9b/rs1k (stages/98_rs1k_9b.sh); pool, harness, draw, window, estimator, lr, scale seed: rs1's.\n"
        "# impl_rs1k = impl_rs1 byte for byte except this file and dopt_rl/trainer.py (impl_t4d1's _compute_ref_log_prob\n"
        "# override added, unchanged). rs1's file (md5 3edc983f) with ONLY these changes:\n"
        "#   actor.use_kl_loss          false -> true, kl_loss_coef 0.05, kl_loss_type low_var_kl (impl_t4d1's three lines);\n"
        "#                              reference = veRL's adapter-off pass on model.path = the merged start (cs3)\n"
        "# Unchanged: loss_agg_mode seq-mean-token-mean (t4d1c: token-mean), bypass_mode true, everything else.\n"
        "#\n# ---- rs1's header follows ----\n")
y2 = head + y2
body = lambda s: [l for l in s.splitlines() if not l.lstrip().startswith("#")]
d = [(p, q) for p, q in zip(body(y), body(y2)) if p != q]
assert len(body(y2)) == len(body(y)) + 2 and len(d) >= 1 and d[0][0].startswith("    use_kl_loss: false"), d[:2]
wr(DST + "/configs/b1_9b.yaml", y2)

lines = ["%s *%s\n" % (md5(os.path.join(DST, n)), n) for n in names]
wr(DST + "/MD5SUMS", "".join(lines))
print("--- impl_rs1k against impl_rs1")
for n in names:
    print("%-34s %s %s" % (n, md5(os.path.join(DST, n)), "equal" if md5(os.path.join(DST, n)) == md5(os.path.join(SRC, n)) else "CHANGED (rs1: %s)" % md5(os.path.join(SRC, n))))
chg = [n for n in names if md5(os.path.join(DST, n)) != md5(os.path.join(SRC, n))]
assert chg == ["configs/b1_9b.yaml", "dopt_rl/trainer.py"], chg

# ---- the start file: the file rs1 started from, byte for byte (cs3 + the three stored held-out reference folders)
se = rd(R9 + "/rs1/START_USED.env")
assert se == rd(P + "/START.env.cs3") and "START_MODEL=%s/merged_run3\n" % R9 in se and "START_NAME=cs3\n" in se
assert hashlib.sha1(se.encode()).hexdigest() == rd(R9 + "/rs1/START_USED.sha1").strip()
for f in ("T1pub", "T4", "T3"):
    assert "START_REF_%s=%s/start_ref/cs3/%s\n" % (f, P, f) in se
wr(OUT + "/START_rs1k.env", se)

# ---- stage 98 = stage 87 on the new tree and run directory, start file fixed
s = rd(ST + "/87_rs1_9b.sh")
s = rep(s, "#!/bin/bash\n", "#!/bin/bash\n"
        "# 98_rs1k_9b = stage 87 (rs1, header below) run again in full with a KL term of 0.05 to its start model cs3 (decision\n"
        "# 12-14: rs1 was stopped at update 8, think-budget share .038 -> .195 with KL 0). Differences from 87, nothing else:\n"
        "#   code     $R9/impl_rs1k = impl_rs1 byte for byte except configs/b1_9b.yaml (use_kl_loss true, kl_loss_coef 0.05,\n"
        "#            kl_loss_type low_var_kl) and dopt_rl/trainer.py (impl_t4d1's _compute_ref_log_prob override added: one\n"
        "#            adapter-on forward before the first KL reference pass of a trainer process); MD5SUMS checked\n"
        "#   run dir  $R9/rs1k (fresh LoRA, fresh optimizer and sampler, adv_scale.json seeded from the same seed file)\n"
        "#   start    $P/START_rs1k.env, written at install = the file rs1 started from (cs3 = merged_run3 and the three stored\n"
        "#            held-out reference folders); the stage does not wait for a start decision\n"
        "# Same pool_rs1, harness_rs1, T1pub stack, SPEC.env, draw (T1pub 103 / T3 14 / T4 11), 2-call window, estimator c,\n"
        "# lr 1e-5, LoRA r64 / a128, progress rule (window 6), STOP_REQUEST stop, checkpoint every update with its Drive backup\n"
        "# (gdrive:dopt_backup/orchard/project/dopt_b1_9b/rs1k). Held-out: 99_evalrs1k_9b.\n"
        "# Stop: the progress rule, or touch dopt_b1_9b/rs1k/STOP_REQUEST.\n")
s = rep(s, "\nIMPL=$R9/impl_rs1\n", "\nIMPL=$R9/impl_rs1k\n")
s = rep(s, "\nRUN=$R9/rs1\n", "\nRUN=$R9/rs1k\n")
s = rep(s, "\nME=87_rs1_9b\n", "\nME=98_rs1k_9b\n")
s = rep(s, "\nST=$P/START.env\n", "\nST=$P/START_rs1k.env\n")
a = s.index("if [ ! -s $ST ]; then\n")
endm = "    sleep 20\n  done\nfi\n"
b = s.index(endm, a) + len(endm)
assert "waiting for $ST" in s[a:b] and s[a:b].count("\nfi\n") == 1 and s[a:b].count("\n") == 7, s[a:b]
s = s[:a] + '[ -s $ST ] || { log "ABORT: $ST missing (the cs3 start file, written at install)"; exit 2; }\n' + s[b:]
s = rep(s, "grep -q '^    use_kl_loss: false' $IMPL/configs/b1_9b.yaml && grep -q '^  save_freq: 1' $IMPL/configs/b1_9b.yaml \\\n",
        "grep -q '^    use_kl_loss: true' $IMPL/configs/b1_9b.yaml && grep -q '^    kl_loss_coef: 0.05' $IMPL/configs/b1_9b.yaml \\\n"
        "  && grep -q '^    kl_loss_type: low_var_kl' $IMPL/configs/b1_9b.yaml && grep -q '^  save_freq: 1' $IMPL/configs/b1_9b.yaml \\\n")
s = rep(s, "lacks KL 0 / save_freq 1", "lacks KL 0.05 / save_freq 1")
code = s.split("set -uo pipefail", 1)[1]
assert "impl_rs1\n" not in code and "$R9/rs1\n" not in code and "87_rs1" not in code and "$P/START.env" not in code
wr(OUT + "/98_rs1k_9b.sh", s)

# ---- eval_rs1k.sh / readouts_rs1k.sh: the run, its eval directory and the arm names; rs1_prep's own files stay
def k(s, back, extra=()):
    s = rep(s.replace("rs1", "rs1k"), "RS1_EVAL", "RS1K_EVAL", 1)
    for a_, b_ in back:
        assert a_ in s, a_
        s = s.replace(a_, b_)
    for a_, b_ in extra:
        s = rep(s, a_, b_, None)
    return s

s = k(rd(P + "/eval_rs1.sh"), (("rs1k_prep", "rs1_prep"), ("measure_orch_rs1k.sh", "measure_orch_rs1.sh")),
      (("88_evalrs1k_9b.sh", "99_evalrs1k_9b.sh"), ("as stage 87\n", "as stage 98\n")))
s = rep(s, "#!/bin/bash\n", "#!/bin/bash\n"
        "# eval_rs1k.sh = eval_rs1.sh (header below) for rs1k (rs1 with KL 0.05 to cs3): run dir dopt_b1_9b/rs1k, output\n"
        "# dopt_b1_9b/rs1k_eval, arm rs1k_qwen35_9b_g<N>, readouts by readouts_rs1k.sh. Same measurement script\n"
        "# (rs1_prep/measure_orch_rs1.sh), held-out files (rs1_prep/heldout) and stored cs3 episodes (rs1_prep/start_ref/cs3).\n")
assert "RUN=$R9/rs1k;" in s and "EVD=${RS1K_EVAL:-$R9/rs1k_eval}" in s and "MEAS=$P/measure_orch_rs1.sh\n" in s
assert "bash $P/readouts_rs1k.sh" in s and "ARM=rs1k_qwen35_9b_g$N" in s
wr(OUT + "/eval_rs1k.sh", s)

s = k(rd(P + "/readouts_rs1.sh"), (("rs1k_prep", "rs1_prep"), ("harness_rs1k", "harness_rs1")), (("(stage 88,", "(stage 99,"), ("stage 88\n", "stage 99\n")))
s = rep(s, "#!/bin/bash\n", "#!/bin/bash\n"
        "# readouts_rs1k.sh = readouts_rs1.sh (header below) for rs1k: episodes of dopt_b1_9b/rs1k_eval, tables\n"
        "# rs1k_eval/tables/{readout_rs1k_<F>, readout_start_<F>, pair_rs1k_start_<F>, pair3_rs1k_vs_start_<F>}; same scripts,\n"
        "# held-out files and stored cs3 episodes.\n")
assert "RUN=$R9/rs1k;" in s and "EVD=${RS1K_EVAL:-$R9/rs1k_eval}" in s and "H=$R9/harness_rs1;" in s and "P=$R9/rs1_prep;" in s
wr(OUT + "/readouts_rs1k.sh", s)

# ---- stage 99 = stage 88 on the new run
s = rd(ST + "/88_evalrs1_9b.sh")
s = rep(s, "eval_rs1.sh", "eval_rs1k.sh", None)
s = rep(s, "readouts_rs1.sh", "readouts_rs1k.sh", None)
s = rep(s, "rs1_eval", "rs1k_eval", None)
s = rep(s, "$R9/rs1/DONE", "$R9/rs1k/DONE", 2)
s = rep(s, "rs1/DONE missing", "rs1k/DONE missing", 1)
s = rep(s, "stage 87 has not stopped", "stage 98 has not stopped", 1)
s = rep(s, "ME=88_evalrs1_9b\n", "ME=99_evalrs1k_9b\n", 1)
s = rep(s, "MD5SUMS_eval", "MD5SUMS_evalk", None)
s = rep(s, "#!/bin/bash\n", "#!/bin/bash\n"
        "# 99_evalrs1k_9b = stage 88 (header below) for rs1k (98_rs1k_9b: rs1 with KL 0.05 to cs3): the checkpoint the run\n"
        "# stops at, by rs1_prep/eval_rs1k.sh, output dopt_b1_9b/rs1k_eval, paired with cs3's stored held-out episodes\n"
        "# (rs1_prep/start_ref/cs3/{T1pub,T4,T3}); file list MD5SUMS_evalk. Stop: touch dopt_b1_9b/rs1k_eval/STOP.\n")
code = s.split("set -uo pipefail", 1)[1]
assert "rs1_eval" not in code and "eval_rs1.sh" not in code and "/rs1/" not in code and "88_" not in code
wr(OUT + "/99_evalrs1k_9b.sh", s)
print("built in", OUT)
