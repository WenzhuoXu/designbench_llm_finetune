"""Token and input layout shared by the harness-side extractor (state.py) and the torch side (model.py, fit.py);
no harness import, so the torch python can read it."""

N_HASH = 4096                        # name-hash buckets; index 0 is padding
KINDS = {"cont": 0, "int": 1, "cat": 2, "bool": 3}
SOURCES = ("teacher", "base", "cs3", "rl")
OUTCOMES = ("gain", "nogain", "infeas", "invalid")
VAR_F = 7
CON_F = 4
GLOBALS = (["calls_used", "calls_left", "w_next", "feasible", "gain_start", "level_slog", "calls_since_gain",
            "gain_1", "gain_3", "gain_5"]
           + [f"last{i}_{o}" for i in (1, 2, 3) for o in OUTCOMES]
           + ["n_constraints", "frac_sat", "decisions"])
GAIN_COLS = (4, 7, 8, 9)             # divided by S_fit,{F,phase} when the model reads them (model.Data)
M_CLIP = 1.0e3
LEVEL_COL = 5                        # GLOBALS[5] = level_slog = slog(L); improve L = U(incumbent)
LOG_UTILITY_FAMILIES = ("T4",)       # dopt_rl/reward.py UTILITY: T4|improve pays ln-cost; T1-T3 improve: objective / s_P
