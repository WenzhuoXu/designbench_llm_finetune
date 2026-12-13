#!/bin/bash
set -e
cd /trace/scratch/biosimmlab/wxu2/dopt/t2pubfam_20261213
D=/trace/scratch/biosimmlab/wxu2/dopt/data/families/t2pub_v1
cp -p $D/heldout.jsonl $D/heldout.precut.jsonl
cp -p $D/train.jsonl $D/train.precut.jsonl
PY=/trace/scratch/biosimmlab/wxu2/dopt/envs/harness/bin/python
$PY write_labels.py $D srch table.json > logs/write_labels_cut.log 2>&1
$PY page_tables.py table.json > page_tables.md 2> logs/page_tables.err
echo done
