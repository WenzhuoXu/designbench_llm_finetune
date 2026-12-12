# lab27 round 3, second collection stage (12-12)

- Installed 11:44:52 as dopt_sft/stages/75_lab27r3b_9b.sh. Withdrawn 11:46:12 by renaming it to
  75_lab27r3b_9b.sh.withdrawn_20261212, before it started: the coordinator had restarted stage 74 at 11:44:21 for the
  same units.
- Still on Orchard, not listed by the chain: dopt_b1_9b/lab27/lab27_chain_r3b.sh with its MD5SUMS_r3b, and
  cache/home_r3b (119M, seeded copies of ~/.triton, ~/.nv/ComputeCache and ~/.cache/flashinfer).
- Carried by the next collection stage:
  - HOME and the caches off $HOME (lab27_chain_r3b.sh);
  - the loop and exit 4 when units remain with no progress (75_lab27r3b_9b.sh).
