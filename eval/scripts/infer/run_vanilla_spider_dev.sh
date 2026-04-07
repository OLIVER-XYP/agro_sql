#!/bin/bash
ROOT_DIR="/volume/pt-coder/users/hxyan/agentic-sql"
EVAL_DIR="/volume/pt-coder/users/hxyan/agentic-sql/eval"
DATA_DIR="/volume/pt-coder/users/hxyan/agentic-sql/eval/data"
# Model path
DB_PATH="$DATA_DIR/spider/database"
# Data path
DATA_PATH="$DATA_DIR/dev_spider.json"
GOLD_PATH="$DATA_DIR/spider/dev_gold.sql"
# Output directory
OUTPUT_PATH="$EVAL_DIR/outputs/infer_results/Qwen2.5-Coder-32B-Instruct_dev_spider_output.json"
MODEL_PATH="/volume/pt-coder/users/hxyan/agentic-sql/model/Qwen2.5-Coder-32B-Instruct"

MODE=greedy_search
TP=4
TEMPERATURE=0.7

# echo "=== Running Inference ==="
# python3 infer.py \
#     --input_file "$DATA_PATH" \
#     --output_file "$OUTPUT_PATH" \
#     --temperature $TEMPERATURE \
#     --n 8 \
#     --backend vllm \
#     --pretrained_model_name_or_path "$MODEL_PATH" \
#     --tensor_parallel_size $TP 

echo "=== Running Evaluation ==="
python3 evaluate_spider.py \
    --pred "$OUTPUT_PATH" \
    --gold "$GOLD_PATH" \
    --db_path "$DB_PATH" \
    --mode $MODE
./scripts/infer/run_vanilla_spider_dev.sh