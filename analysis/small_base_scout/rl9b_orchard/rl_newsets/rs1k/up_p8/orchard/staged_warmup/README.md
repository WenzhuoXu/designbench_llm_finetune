# Staged: small-batch FSDP2 warm-up (not installed)

Coordinator 12-19 10:35: goes in with the next impl switch only. `dopt_rl/trainer.py` = impl_exr1b's trainer.py with one
change in `_compute_ref_log_prob`: the adapter-on first forward (t4d1 dtype fix, once per trainer process) runs on
`WARM_ROWS` = 4 real rows of the batch instead of the whole batch. Its log_probs are discarded either way. Measured cost of
the whole-batch form: exr1 803 s (update 1) and 643 s (update 2); txr1 354-759 s per process start.
To use: copy into the next impl directory's dopt_rl/ (temp name + mv), refresh MD5SUMS.
