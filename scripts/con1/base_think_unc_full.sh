#!/bin/bash
# base_think_unc_full.sh : arm D-unclear-full of the 11-28 base-model read (parent's order): D-unclear exactly as run on
# drc (answer form 'dirunc', every arm-D setting: base, no adapter, thinking, temperature 0, think budget 8,000, answer
# cap 1,024, metrics named, reasoning effort at the template's default, --no-defined-terms) on all 5,087 questions,
# Orchard 4 x H100 (base_think.sh, ARMS one arm). Before the servers start: form_render_check.py on every question
# (arm D's prompt rendered with arm D's code, con1_repo_v4, has arm D's recorded prompt_tokens; the new prompt is arm
# D's with the dirunc clause inserted once and nothing else changed); abort on any failure.
#   sbatch -p advanced --qos=adv_4gpu_qos -A ccm --gres=gpu:4 -c 32 --mem=256G -t 8:00:00 \
#     -o $HOME/con1_unc/logs/unc_full_%j.out --wrap "bash $HOME/con1_repo_unc/scripts/con1/base_think_unc_full.sh"
set -uo pipefail
B=/project/community/wxu2
R=${REPO:-$HOME/con1_repo_unc}
O=${OUT:-$HOME/con1_unc}
Q=${QUERIES:-$B/con1/noconf/queries_v3.jsonl}
VENV=$B/rl/envs/vllm
MODEL=$B/rl/hf/hub/models--Qwen--Qwen3.8-27B/snapshots/1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0
INSERT=", or 'unclear' if its direction cannot be determined from the information shown"
mkdir -p "$O/logs"
export HF_HOME=$B/rl/hf HF_HUB_CACHE=$B/rl/hf/hub HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1
export PYTHONPATH=$R CON1_DIR=$R/scripts/con1 TOKENIZERS_PARALLELISM=false
# every question of the file, once
[ -s "$O/all_questions.tsv" ] || "$VENV/bin/python" -c '
import json, sys
with open(sys.argv[2], "w") as fo:
    for l in open(sys.argv[1]):
        q = json.loads(l)
        for j in range(len(q["moves"])):
            fo.write("%s\t%d\n" % (q["sid"], j))' "$Q" "$O/all_questions.tsv"
echo "=== $(date '+%F %T') form_render_check on $(wc -l < $O/all_questions.tsv) questions"
"$VENV/bin/python" "$R/scripts/con1/form_render_check.py" --queries "$Q" --tokenizer "$MODEL" --subset "$O/all_questions.tsv" \
  --form dirunc --ref-targets "$HOME/con1_repo_v4/scripts/con1" --ref-form dir \
  --ref-preds "$HOME/con1_base_think2/preds_base_v3_dir_8k.jsonl" --insert "$INSERT" \
  > "$O/logs/form_render_check_job${SLURM_JOB_ID:-x}.txt" 2>&1
RC=$?; tail -4 "$O/logs/form_render_check_job${SLURM_JOB_ID:-x}.txt"
[ $RC -eq 0 ] || { echo "ABORT: form_render_check failed"; exit 6; }
REPO=$R OUT=$O QUERIES=$Q ARMS="base_v3_dirunc_8k:dirunc:1:8000:all" exec bash "$R/scripts/con1/base_think.sh"
