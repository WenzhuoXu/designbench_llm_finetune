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
