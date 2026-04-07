#!/bin/bash
ROOT_DIR="/volume/pt-coder/users/hxyan/agentic-sql"
EVAL_DIR="/volume/pt-coder/users/hxyan/agentic-sql/eval"
DATA_DIR="/volume/pt-coder/users/hxyan/agentic-sql/eval/data"
# Model path
DB_PATH="$DATA_DIR/bird/dev_20240627/dev_databases"
# Data path
DATA_PATH="$DATA_DIR/dev_bird.json"
GOLD_PATH="$DATA_DIR/bird/dev_20240627/dev.json"
# Output directory
OUTPUT_PATH="$EVAL_DIR/outputs/infer_results/stage1_dev_bird_output.json"
MODEL_PATH="/volume/pt-coder/users/hxyan/sql-rl/csc_sql/outputs/cscsql_bird/qwen3-coder-8b-sft14-BirdSyn-filtered1-cl-stage1"

MODE=greedy_search
TP=4
TEMPERATURE=0.7

echo "=== Running Inference ==="
python3 infer.py \
    --input_file "$DATA_PATH" \
    --output_file "$OUTPUT_PATH" \
    --temperature $TEMPERATURE \
    --n 8 \
    --backend vllm \
    --pretrained_model_name_or_path "$MODEL_PATH" \
    --tensor_parallel_size $TP \
    --max_tokens 16384 \
    --max_model_len 32768

echo "=== Running Evaluation ==="
python3 evaluate_bird.py \
    --pred "$OUTPUT_PATH" \
    --gold "$GOLD_PATH" \
    --db_path "$DB_PATH" \
    --mode $MODE
