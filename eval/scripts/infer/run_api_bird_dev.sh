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
OUTPUT_PATH="$EVAL_DIR/outputs/infer_results/gpt5.2_dev_bird_output.json"

MODE=greedy_search
BASE_URL=https://aihubmix.com/v1
MODEL=gpt-5.2
KEY=sk-BFZfDHa69XQcBVFc96DbE1DfB5E54f3bA979Bb7005FcA4B0
CONCURRENCY=32
TEMPERATURE=0.7

# echo "=== Running Inference ==="
# python3 infer.py \
#     --input_file "$DATA_PATH" \
#     --output_file "$OUTPUT_PATH" \
#     --temperature $TEMPERATURE \
#     --n 1 \
#     --backend openai \
#     --api_base_url $BASE_URL \
#     --api_key $KEY \
#     --api_model $MODEL \
#     --concurrent_requests $CONCURRENCY


echo "=== Running Evaluation ==="
echo "=== Running Evaluation ==="
python3 evaluate_bird.py \
    --pred "$OUTPUT_PATH" \
    --gold "$GOLD_PATH" \
    --db_path "$DB_PATH" \
    --mode $MODE
