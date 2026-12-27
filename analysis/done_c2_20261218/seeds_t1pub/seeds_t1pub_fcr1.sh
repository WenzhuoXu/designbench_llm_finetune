#!/bin/bash
# fcr1g17 on T1pub seeds 3..K-1; starts when cs3's client for seeds 0..K-1 has ended (measure_t1pub.sh touches
# state/sft_T1pub.n<K>.done before its verify), stopping cs3's server (verify needs none).
D=/storage/wxu/done_c2
K=${K:?K} HANDOFF_FILE=$D/seeds_t1pub/meas_cs3/state/sft_T1pub.n$K.done \
HANDOFF_KILL="lora-modules sft9b_r3=/home/wxu/dopt_9b/run3/final" \
bash $D/code/seeds_t1pub_merged.sh merged_fcr1g17 fcr1_qwen35_9b_g17 $D/meas_fcr1g17/episodes_T1pub \
  "Qwen/Qwen3.5-9B@c2022362+fcr1-step17-adapter@67fe0ef47b02(merged on the fcr1 start 'pkb1g18', /project/community/wxu2/dopt_b1_9b/merged_pkb1g18)" \
  "fcr1 step 17 (fcr1/ckpt_gpg/global_step_17/actor) (LoRA r/alpha 64 128.0, merged bf16; drc copy of Orchard dopt_b1_9b/merged_fcr1g17)"
