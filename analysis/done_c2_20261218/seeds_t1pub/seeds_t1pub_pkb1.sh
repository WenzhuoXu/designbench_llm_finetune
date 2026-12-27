#!/bin/bash
# pkb1g18 (item 4, time left on GPU 4) on T1pub seeds 3..K-1; starts when fcr1g17 has released GPU 4.
D=/storage/wxu/done_c2
K=${K:?K} HANDOFF_FILE=$D/seeds_t1pub/meas_fcr1_qwen35_9b_g17/GPU_RELEASED \
bash $D/code/seeds_t1pub_merged.sh merged_pkb1g18 pkb1_qwen35_9b_g18 $D/meas_pkb1g18/episodes_T1pub \
  "Qwen/Qwen3.5-9B@c2022362+pkb1-step18-adapter@7ccab7603063(merged on the pkb1 start 'imp1g17', /project/community/wxu2/dopt_b1_9b/merged_imp1g17)" \
  "pkb1 step 18 (pkb1/ckpt_gpg/global_step_18/actor) (LoRA r/alpha 64 128.0, merged bf16; drc copy of Orchard dopt_b1_9b/merged_pkb1g18)"
