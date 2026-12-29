# T1pub held-out added seeds: k (coordinator order 12-27)

Rule: from the stored seeds 0-2 episodes, paired difference fcr1g17 - cs3 in total S_40; s_b^2 = circuit component,
s_w^2 = seed component; k = smallest multiple of 3 with s_w^2 / k <= s_b^2, capped by the largest multiple of 3 at
which both lines finish on GPU 4 before 00:15 on 12-28.

## Components (k_rule.py; drc seeds_t1pub/krule/k_rule_s012.json)

Each episode rescored against the record file data/T1pub.jsonl (= Orchard rs1_prep/heldout/T1pub.jsonl, sha256
1c4d2be3), T1pub linear, as dopt.rescore score; the per-pair d equal fcr1_eval/tables/pair3_fcr1_vs_cs3_T1pub.md.
(cs3's run-time footers were written against the 12-13 file sha256 981810aa: same prompt fields, other witnesses.)
One-way random-effects ANOVA, 4 circuits x 3 seeds:
MS_between = .0544, MS_within = .0486 -> s_w^2 = .0486, s_b^2 = (.0544 - .0486) / 3 = .0019.
s_w^2 / k <= s_b^2 first at k = 27.

## Time bound

Time per episode on drc GPU 4 at 12 concurrent episodes (the stored serving and today's CONC): stored drc cs3 seeds 0-2
reading (12-13, same card, same server): mean wall 2876 s (48 min), max 4230 s; today's cs3 run 12:57-13:07: 102
decisions in 9.5 min over 12 slots = one 40-decision episode per 45 min per slot.
Line time for N = 4 (k - 3) new episodes, slots refilled: N / 12 x 48 min + 23 min tail (max - mean).
Each line releases GPU 4 when its client ends (replay verify on the CPU); server start ~5 min.
cs3 from 12:57; k = 21: 72 episodes, 311 min -> 18:09; fcr1g17 18:14 -> 23:25 (50 min before 00:15).
k = 24: 84 episodes, 359 min per line -> 01:01, past 00:15.
Bound = 21. k = min(27, 21) = 21: seeds 0-20, new seeds 3-20, 72 new episodes per line.
Measured time per episode of today's runs: see the tables (wall per episode) when the runs end.

## Strict recompute (12-27 20:xx)

k_rule.py on cells.py (each (circuit, seed) cell needs a footer without `failed`; no cell filled in), seeds 0-2,
scoring file data/T1pub.jsonl sha256 1c4d2be308fccbf3f7b1822236a97417435df8fa6c94af4c7d948ce88afeeaf7:
fcr1g17 files 12, footers 12, failed 0, cells 12; cs3 files 12, footers 12, failed 0, cells 12; pairs used 12.
s_w^2, s_b^2, k_rule and the 12 differences are identical to the first computation (no cell had been filled).
drc seeds_t1pub/krule/k_rule_s012_strict.json.

## Measured time per episode (runs ended 12-28)

drc GPU 4, one vLLM server, 12 episodes at once. Seeds 3-20 (72 new episodes per line), wall per episode mean (max):
cs3 2534 s (4166 s), client 12:57 -> 17:56 12-27; fcr1g17 3450 s (5715 s), client 18:00 -> 00:15 12-28 (22,503 s).
The bound assumed 48 min (2876 s) per episode for both lines; fcr1g17 ran 20% longer, ending at 00:15 instead of 23:25.

## pkb1g18 (12-28)

Client 00:20 -> 06:14 12-28 (21,273 s); its vLLM server stopped when the client ended. Seeds 3-20: wall per episode
3275 s mean (4920 s max). Strict cells 84/84, 0 failed. S_40 seeds 0-20 .408 (.148/.016); pkb1g18 - cs3 +.090
(.032; .024); fcr1g17 - pkb1g18 -.002 (.013; .024). Tables seeds_t1pub/tables/pair3_{pkb1g18_vs_cs3,fcr1g17_vs_pkb1g18}_T1pub_s*.

## Held-out seed expansion T4 / T3 / T2pub (12-28)

Rule (coordinator 12-28, owner 12-27): k = ceil(s_w^2 / s_b^2) from the paired fcr1g17 - cs3 S_40 on the record file,
one-way over problems; a family runs in 3-seed blocks while k > seeds done, cap seeds 0-20.
T4 (`seeds_ext/seeds_ext_t4.sh`, slurm-mcp j3821, drc GPU 4, 06:35 -> 12:39): seeds 0-2 k none, 0-5 k 8 (s_b^2 .00297,
s_w^2 .02237), 0-8 k 4 (s_b^2 .00783, s_w^2 .02587) -> stop at seeds 0-8. Block times: cs3 5,327 / 5,810 s, fcr1g17
5,394 / 4,862 s, 30 episodes at once on one server; failed footers 0. Tables in BASELINES_C2.md "T4 held-out, added seeds".
The rule's k from 3 seeds moved from none to 8 to 4 on T4, so T3 (k 3 at seeds 0-2) and T2pub (k 2) also run one block,
seeds 3-5, and the rule is recomputed on seeds 0-5 (coordinator 12-28 ~13:00).
T3 then T2pub (`seeds_ext/seeds_ext_t3t2.sh`, slurm-mcp j3822, drc GPU 4, from 13:14): each line served as its stored
seeds 0-2, read from the stored headers and scripts:
- cs3 T3: stored = drc rl9beval/meas_cs3_s12 (seed 0 from meas_r3, 12-06); base + run3 LoRA, gpu-mem .90, max-num-seqs
  48, client code_r3/dopt9b_measure_r3.sh (harness repo_meas), problem file meas/data/v4.1/T3/heldout.jsonl;
- cs3 T2pub: stored = drc t2pub/meas_cs3 (12-12); same server at gpu-mem .75, client t2pub/code/measure_t2pub.sh
  (harness t2pub/repo), problem file t2pub/data/heldout.jsonl;
- fcr1g17: merged bf16 (rl9b, .90, 64), client measure_seeds.sh (harness 55159df) on data/{T3,T2pub}.jsonl.
Problem files: the problem_sha set of each file equals the stored headers' (cs3's T3 / T2pub files differ from the record
file only in witnesses_private, reference_class, witnesses_superseded; scoring is on the record file). First prompts of
the stored seeds 0-2 are md5-equal across the two lines on every T3 and T2pub problem; ctx0.py rechecks this over all
seeds after each block. CONC 30 for every line (stored: T3 cs3 10, T2pub cs3 30, fcr1g17 4 Orchard servers).
T3 finished pair on the added seeds: `seeds_ext/fin_t3_ext.sh 3 5` runs the stored finisher (fin_drc_ext.sh: leaders.py,
fin_c2_t3t4.py in /storage/wxu/dopt/fin_t3, score_c2.py), unchanged on the CPU, on copies of the seed 3-5 episodes, then
paired_c2.py on seeds 0-5 and 3-5.
T3 seeds 3-5 ended 18:02 (cs3 8,751 s, fcr1g17 8,301 s; failed 0; first prompts equal on seeds 0-5): rule on seeds 0-5
k = 23 (s_b^2 .00048, s_w^2 .01108, mean d +.027) > 6, so T3 continues; block seeds 6-8 started 18:02 in j3822. Tables
and the finished pair on seeds 0-5 in BASELINES_C2.md "T3 held-out, added seeds 3-5".
Order of blocks (coordinator 12-28 18:30): after T3 block 6-8, T2pub block seeds 3-5, then one block per family in turn
(T2pub, T3, ...), each family only while its own k > seeds done, cap seeds 0-20. `seeds_ext/handoff_alt.sh` (slurm-mcp
j3823, CPU) watches j3822's driver: if it starts T3 block 9-11 it is stopped by TERM while the cs3 server loads (no episode
started) and `seeds_ext/seeds_ext_alt.sh` takes over (same serving, clients, checks and rule as seeds_ext_t3t2.sh; seeds
done per family = the last k_rule file written). If T3's rule is met at seeds 0-8, the running driver goes on to T2pub
itself.
T3 seeds 6-8 ended 23:04 (cs3 8,942 s, fcr1g17 8,967 s; failed 0): rule on seeds 0-8 k = 68 (s_b^2 .00015, s_w^2 .01017,
mean d +.0285) > 9. Hand-over at 23:04:42 as planned (T3 block 9-11 stopped before any episode); T2pub block seeds 3-5
started 23:05 under seeds_ext_alt.sh (j3823); T3 block 9-11 follows it. Tables in BASELINES_C2.md "T3 held-out, added
seeds 6-8". fin_t3_ext.sh now joins every finished block (seeds 0-HI and 3-HI).
Order 12-28 23:55: T3 on drc ends at seed 11; Orchard measures T3 seeds 12-20 (stage 98zz_t3s1220_9b, record file
data/T3.jsonl sha256 10261468). drc GPU 4: T2pub 3-5 (running) -> T3 9-11 -> T2pub blocks while its own k > seeds done.
`seeds_ext/cap_t3.sh` (slurm-mcp j3828) stops seeds_ext_alt.sh by TERM if it begins T3 block 12-14 (before any episode)
and restarts it with ORDER=T2pub.
Problem files of the drc T3 blocks: cs3 seeds 3-5 and 6-8 ran on meas/data/v4.1/T3/heldout.jsonl (sha256 3a9e29ad, the
file of the stored cs3 seeds 0-2; same 10 problems and problem_sha as the stored cs3 headers; differs from the record file
in witnesses_private, reference_class, witnesses_superseded); fcr1g17 seeds 3-5 and 6-8 on data/T3.jsonl (sha256 10261468
= record). Every T3 table (line_sb.py, pair3_fam.py, k_rule.py, score_c2.py/paired_c2.py for the finished pair) rescores
all episodes on data/T3.jsonl (sha256 10261468); no footer score is used.
T2pub seeds 3-5 ended 01:10 12-29 (cs3 3,268 s, fcr1g17 3,982 s; failed 0; first prompts equal on seeds 0-5): rule on
seeds 0-5 k = ceil(s_w^2/s_b^2) = 5 (s_b^2 .00219, s_w^2 .00991, MS_between .02306, mean d +.0309; k_rule field 6) <= 6,
so T2pub ends at seeds 0-5. T3 block seeds 9-11 started 01:10 (k on seeds 0-8 = 68); after it no drc block is left (T3
capped at seed 11, T2pub closed). Tables in BASELINES_C2.md "T2pub held-out, added seeds 3-5".
T3 seeds 9-11 ended 05:59 12-29 (cs3 8,355 s, fcr1g17 8,729 s; failed 0; first prompts equal on seeds 0-11): k on seeds
0-11 = none (s_b^2 -.00005). cap_t3.sh stopped the T3 block 12-14 start at 05:59:23 before any episode; seeds_ext_alt.sh
restarted with ORDER=T2pub logged END at 05:59:50 (T2pub closed). drc GPU 4 has no block left since then.
T3 seeds 12-20 from Orchard (stage 98zz_t3s1220_9b, record file data/T3.jsonl 10261468 for both lines), brought from
Drive with md5 180/180. k on seeds 0-20 = 32 (s_b^2 .00024, s_w^2 .00749, mean d +.015; k_rule field 33) > 21 = the cap
of seeds 0-20. Tables in BASELINES_C2.md "T3 held-out, seeds 0-20".
12-29 06:35: coordinator order c54bc5b9 (T3 seeds 21-32 on drc) was withdrawn before any start; T3 is closed at seeds 0-20
(rule: 3-seed blocks while k > seeds done, cap seeds 0-20; k = 32 > cap). No seed 21+ episode exists; GPU 4 idle, no order.
For the record (coordinator, read at source 05:27 on Orchard dopt_b1_9b/t1pubw_eval, fixed stack, seeds 0-20): T1pub cs3
.314 59/84, fcr1g17 .413 66/84; pair +.098 (.040; .025) 4/0. drc's own T1pub stack keeps the shared waveform variable, so no
T1pub line is read on drc.
