#!/usr/bin/env bash
# Fixed schedule from MUCS_EXPERIMENT_PROTOCOL.md. No downloads or paid services.
set -euo pipefail

if [[ $# -ne 5 ]]; then
  echo "Usage: SARA_PYTHON_BIN=python $0 MODEL_ID MODEL_REVISION DATA_DIR OUTPUT_DIR MODEL_CACHE" >&2
  exit 2
fi

sara_model_id=$1
sara_model_revision=$2
sara_data_dir=$3
sara_output_dir=$4
sara_model_cache=$5
sara_python_bin=${SARA_PYTHON_BIN:-python}

# The starting checkpoint is selected using validation only, before this run.
# Skip baseline evaluation here so the blind test is first decoded after all
# fixed training updates. The separate evaluator scores frozen baselines later.
"$sara_python_bin" -m training.train_whisper_lora \
  --train-manifest "$sara_data_dir/train.jsonl" \
  --validation-manifest "$sara_data_dir/validation.jsonl" \
  --test-manifest "$sara_data_dir/test.jsonl" \
  --output-dir "$sara_output_dir" \
  --model-name "$sara_model_id" \
  --revision "$sara_model_revision" \
  --model-cache "$sara_model_cache" \
  --local-files-only \
  --language hi --device cpu --cpu-threads 8 \
  --lora-scope decoder --lora-r 16 --lora-alpha 32 --lora-dropout 0.05 \
  --batch-size 1 --gradient-accumulation-steps 2 \
  --learning-rate 0.00005 --weight-decay 0.01 \
  --warmup-steps 32 --lr-scheduler linear --max-steps 512 \
  --seed 42 --save-steps 128 --save-total-limit 2 --log-steps 16 \
  --eval-samples 32 --generation-max-new-tokens 256 \
  --allow-weak-labels --skip-baseline-eval --merge-model
