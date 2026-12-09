"""Token and input layout shared by the harness-side extractor (state.py) and the torch side (model.py, fit.py);
no harness import, so the torch python can read it."""

N_HASH = 4096                        # name-hash buckets; index 0 is padding
KINDS = {"cont": 0, "int": 1, "cat": 2, "bool": 3}
SOURCES = ("teacher", "base", "cs3", "rl")
OUTCOMES = ("gain", "nogain", "infeas", "invalid")
VAR_F = 7
CON_F = 4
GLOBALS_V3 = (["calls_used", "calls_left", "w_next", "feasible", "gain_start", "level_slog", "calls_since_gain",
               "gain_1", "gain_3", "gain_5"]
              + [f"last{i}_{o}" for i in (1, 2, 3) for o in OUTCOMES]
              + ["n_constraints", "frac_sat", "decisions"])
GAIN_COLS_V3 = (4, 7, 8, 9)          # divided by S_fit,{F,phase} (x k) when the model reads them (model.Data)

# v4 (roundtable 20261209-162936-8b24, adopted P7, "(3) EXACT CHANGES"): per-problem archive of every evaluated design
# in the stored logs (Gower distance over VectorSpace kinds), read from the archive visible to the row (extract.py).
ARCH_RHO = (0.05, 0.1, 0.2)
ARCH_K = (3, 10, 30)
ARCH_GLOBALS = (["arch_has_feasible", "lmax_slog", "headroom", "ucur_minus_L", "ucur_missing"]
                + [f"{c}_{q}" for c in ("inc", "cur")
                   for q in ([f"ex_r{r}" for r in ARCH_RHO] + [f"lcnt_r{r}" for r in ARCH_RHO]
                             + [f"ex_k{k}" for k in ARCH_K] + [f"md_k{k}" for k in ARCH_K] + ["dbest"])])
GLOBALS = GLOBALS_V3 + ARCH_GLOBALS
# every level difference: v3 gain columns, headroom h, [U(current design) - L], all archive level-excess features
GAIN_COLS = GAIN_COLS_V3 + tuple(GLOBALS.index(n) for n in ARCH_GLOBALS
                                 if n in ("headroom", "ucur_minus_L") or "_ex_" in n)
HEADROOM_COL = GLOBALS.index("headroom")
M_CLIP = 1.0e3
LEVEL_COL = 5                        # GLOBALS[5] = level_slog = slog(L); improve L = U(incumbent)
LOG_UTILITY_FAMILIES = ("T4",)       # dopt_rl/reward.py UTILITY: T4|improve pays ln-cost; T1-T3 improve: objective / s_P
KIND_STORED, KIND_HZN, KIND_RL = 0, 1, 2
