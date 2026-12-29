# Notes for the next measurement kit (12-28)

1. **CPU count of the replay check.** `measure_orch_tlc17b.sh:189` runs `dopt.cli verify --workers $(nproc)`. The script exports `OMP_NUM_THREADS=1`
   (line with `DOPT_AGFEAS`), and `nproc` returns that value, so the check ran with one worker. Use `--workers ${SLURM_CPUS_ON_NODE:?}` (64 in the
   chain job). `nproc --all` returns 208 on orchard-community-4, the whole machine, not the job's 64 CPUs, so it is not the job's count.
   Applied in `t3s1220_prep/run_t3s1220.sh`.
2. **T1pub is the only family where this costs hours**: 84 episodes x up to 40 solves of the agfeas ngspice stack; T2pub, T3 and T4 replay 30 episodes in about a minute.
3. The replay check's exit code (1 when any episode does not reproduce) is not read by the script: it goes on to `score`, and nothing after it opens `verify_<F>.json`
   except the `log` line that prints its first 140 characters.
4. The servers stay loaded while the replay runs, because `eval_tlc17b.sh` stops them only when the measurement script has ended. `run_t3s1220.sh` stops a
   line's servers when its last episode is finished and runs the replay afterwards.
