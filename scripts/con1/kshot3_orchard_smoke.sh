#!/bin/bash
# kshot3 Orchard env check on ONE GPU (coordinator 12-01): the runner's environment; vLLM (tensor parallel 1, eager,
# LoRA = drc update 1's adapter) samples 2 prompts x 1 with a short think budget, the scorer builds samples, and the
# trainer (kshot3_update.py, 1 rank, Orchard's weights) does one forward + backward + step on them. Output in
# $R/smoke/. Copy of /project/community/wxu2/kshot3/orchard_smoke.sh.
set -uo pipefail
W=/project/community/wxu2; R=$W/kshot3; REPO=$W/repo_kshot3; SC=$REPO/scripts/con1; PY=$W/envs/kshot/bin/python
MODEL=$W/hf/models--Qwen--Qwen3.8-27B/snapshots/1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0
AD=$R/upd_0001/adapter; D=$R/smoke; S=/tmp/wxu2_kshot3_smoke; mkdir -p $D $S
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_CACHE=$W/hf TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8 TMPDIR=$S VLLM_CACHE_ROOT=$S/vllm TRITON_CACHE_DIR=$S/triton
export TORCHINDUCTOR_CACHE_DIR=$S/inductor CUDA_CACHE_PATH=$S/nv VLLM_NO_USAGE_STATS=1 PYTHONPATH=$REPO
NV=/usr/local/cuda-13.0; [ -x $NV/bin/nvcc ] || NV=$W/envs/kshot/lib/python3.12/site-packages/nvidia/cu13
export PATH=$W/envs/kshot/bin:$NV/bin:$PATH CUDA_HOME=$NV FLASHINFER_WORKSPACE_BASE=$W/cache/flashinfer
export VLLM_ALLREDUCE_USE_FLASHINFER=0 VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ATTENTION_BACKEND=FLASH_ATTN
echo "=== $(date '+%F %T') smoke on $(hostname) GPU $CUDA_VISIBLE_DEVICES $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1) (repo $(cat $REPO/GIT_COMMIT))"
head -2 $R/pool/pool.jsonl > $D/prompts.jsonl
$PY -c "
import sys, time, json
sys.path.insert(0, '$SC')
from transformers import AutoTokenizer
from vllm.lora.request import LoRARequest
from kshot3_rollout import make_llm, render_prompts, rollout
tok = AutoTokenizer.from_pretrained('$MODEL')
P = [json.loads(l) for l in open('$D/prompts.jsonl')]
t0 = time.time()
llm = make_llm('$MODEL', 1, 8, gpu_memory_utilization=0.9, enforce_eager=True)
print('engine ready %.0f s' % (time.time() - t0), flush=True)
rollout(llm, LoRARequest('smoke', 1, '$AD'), tok, P, render_prompts(tok, P), 1, 1, 200, 200, '$D/rollouts.jsonl', t0)
print('VLLM_SMOKE_OK')
" > $D/vllm.log 2>&1; echo "vllm rc=$? $(grep -E 'engine ready|ROLLOUT|VLLM_SMOKE_OK' $D/vllm.log | tr '\n' ' ')"; grep -E "Error|error" $D/vllm.log | grep -v "WARNING" | tail -3
CON1_LIB=$SC CUDA_VISIBLE_DEVICES= $PY $SC/kshot3_score.py --prompts $D/prompts.jsonl --rollouts $D/rollouts.jsonl \
  --model $MODEL --out $D/samples.jsonl --stats $D/stats.json > $D/score.log 2>&1; echo "score rc=$? $(grep SCORE $D/score.log)"
# the scorer drops groups with nothing to learn (1 sample per prompt): train on the raw rollouts' tokens instead
$PY -c "
import json
out = open('$D/samples_any.jsonl', 'w')
for l in open('$D/rollouts.jsonl'):
    r = json.loads(l)
    c = r['think_ids'] + r['close_ids'] + r['answer_ids']
    m = [1.0] * len(r['think_ids']) + [0.0] * len(r['close_ids']) + [1.0] * len(r['answer_ids'])
    lp = r['think_lp'] + [0.0] * len(r['close_ids']) + r['answer_lp']
    out.write(json.dumps({'key': r['sid'], 'prompt_ids': r['prompt_ids'], 'completion_ids': c, 'mask': m,
                          'adv_tok': [0.1 * x for x in m], 'lp_behav': lp, 'advantage': 0.1}) + '\n')
"
rm -rf $D/upd
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY -m torch.distributed.run --standalone --nproc_per_node 1 \
  $SC/kshot3_update.py --config $REPO/configs/rl/kshot3_drc.yaml --model $MODEL --samples $D/samples_any.jsonl \
  --adapter-in $AD --out $D/upd > $D/update.log 2>&1; echo "update rc=$? $(grep -E '^UPDATE' $D/update.log)"
grep -E "Error|error" $D/update.log | tail -3
echo "SMOKE_DONE $(date '+%F %T')"
