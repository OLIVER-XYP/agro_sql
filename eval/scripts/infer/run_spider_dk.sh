#!/bin/bash
ROOT_DIR="/volume/pt-coder/users/hxyan/agentic-sql"
EVAL_DIR="/volume/pt-coder/users/hxyan/agentic-sql/eval"
DATA_DIR="/volume/pt-coder/users/hxyan/agentic-sql/eval/data"
# Model path
MODEL_PATH="$ROOT_DIR/SkyRL/ckpts/agentic-sql-8B-ckpt/global_step_110/merged_model"
DB_PATH="$DATA_DIR/Spider-DK/database"
# Data path
DATA_PATH="$DATA_DIR/processed_dev_spider_dk.json"
GOLD_PATH="$DATA_DIR/Spider-DK/spider_dk_gold.sql"
# Output directory
OUTPUT_PATH="$EVAL_DIR/outputs/infer_results/sota_spider-dk_dev_output.json"

MODE=major_voting
NUM_GPUS=8
# Inference config
MAX_TURNS=6
TEMPERATURE=0.8
TOP_P=0.7
TOP_K=50
TP_SIZE=1

# echo "=== Running Inference ==="
# python3 infer.py \
#     --model_path "$MODEL_PATH" \
#     --input_path "$DATA_PATH" \
#     --output_path "$OUTPUT_PATH" \
#     --db_path "$DB_PATH" \
#     --max_turns $MAX_TURNS \
#     --temperature $TEMPERATURE \
#     --top_p $TOP_P \
#     --top_k $TOP_K \
#     --num_gpus $NUM_GPUS \
#     --n 8 \
#     --tensor_parallel_size $TP_SIZE

echo "=== Running Evaluation ==="
python3 evaluate_spider.py \
    --pred "$OUTPUT_PATH" \
    --gold "$GOLD_PATH" \
    --db_path "$DB_PATH" \
    --mode $MODE
agentic-sql/eval/./scripts/infer/run_spider.sh