#!/bin/bash
# Teacher endpoint end to end on the toy family (trace CPU job): a handful of
# DeepSeek calls through the student's harness, replay, and rows.
# Usage: sbatch ... slurm/dopt_teacher_check.sh [CALLS]
set -uo pipefail
ROOT=/trace/home/wxu2/dopt
S=/trace/scratch/biosimmlab/wxu2/dopt
PY=$S/envs/harness/bin/python
TOK=$S/hf/Qwen3.8-27B-tok
OUT=$S/runs/harness/teacher_check
CALLS=${1:-3}
export CONDA_PKGS_DIRS=$S/cache/conda_pkgs PIP_CACHE_DIR=$S/cache/pip XDG_CACHE_HOME=$S/cache/xdg HF_HOME=$S/hf/home OMP_NUM_THREADS=1
mkdir -p $OUT
$PY -c 'import transformers, huggingface_hub, jinja2' 2>/dev/null || $S/envs/harness/bin/pip install -q transformers huggingface_hub jinja2
if [ ! -f $TOK/tokenizer.json ]; then
  $PY -c "from huggingface_hub import snapshot_download as s; s('Qwen/Qwen3.8-27B', revision='1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0', local_dir='$TOK', allow_patterns=['tokenizer*', '*.jinja', 'vocab.json', 'merges.txt', 'special_tokens_map.json', 'config.json', 'generation_config.json'])" || exit 3
fi
$PY - "$TOK" "$S/dx38_chat_template.jinja" <<'EOF'
import hashlib, sys
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(sys.argv[1])
t = tok.chat_template if isinstance(tok.chat_template, str) else str(tok.chat_template)
ref = open(sys.argv[2], encoding="utf-8").read()
print("template sha tokenizer", hashlib.sha256(t.strip().encode()).hexdigest()[:16],
      "dx38", hashlib.sha256(ref.strip().encode()).hexdigest()[:16], "equal", t.strip() == ref.strip())
m = [{"role": "system", "content": "S"}, {"role": "user", "content": "U0"},
     {"role": "assistant", "content": "A1"}, {"role": "user", "content": "U1"}]
txt = tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True, preserve_thinking=False)
print("render:", repr(txt[-160:]))
print("close ids", tok.encode("\n</think>\n\n", add_special_tokens=False), "think_end", tok.convert_tokens_to_ids("</think>"))
EOF
cd $ROOT/repo/harness
[ -s $OUT/problems.jsonl ] || $PY -m dopt.cli make-problems --family toy_truss2d --n 2 --split train --out $OUT/problems.jsonl
$PY -m dopt.cli teacher --problems $OUT/problems.jsonl --problem-ids toy_truss2d_0000 --tokenizer $TOK \
    --max-new-calls $CALLS --max-cost 0.5 --out $OUT/episodes
$PY -m dopt.cli verify --episodes $OUT/episodes --problems $OUT/problems.jsonl --out $OUT/verify.json
$PY -m dopt.cli rows --episodes $OUT/episodes --problems $OUT/problems.jsonl --tokenizer $TOK --out $OUT/rows.jsonl
echo "=== done $(date -Is)"
