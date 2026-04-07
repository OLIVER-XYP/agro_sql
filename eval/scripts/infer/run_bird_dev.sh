#!/bin/bash
ROOT_DIR="/volume/pt-coder/users/hxyan/agentic-sql"
EVAL_DIR="/volume/pt-coder/users/hxyan/agentic-sql/eval"
DATA_DIR="/volume/pt-coder/users/hxyan/agentic-sql/eval/data"
# Model path
MODEL_PATH="$ROOT_DIR/SkyRL/ckpts/agentic-sql-8B-ckpt/global_step_110/merged_model"
DB_PATH="$DATA_DIR/dev_20240627/dev_databases"
# Data path
# DATA_PATH="/volume/pt-coder/users/hxyan/agentic-sql/SkyRL/data/bird_dev_sft.json"
DATA_PATH="/volume/pt-coder/users/hxyan/agentic-sql/eval/data/bird/dev_20240627/dev.json"
# GOLD_PATH="$DATA_DIR/dev_20240627/dev.sql"
# Output directory
# OUTPUT_PATH="$EVAL_DIR/outputs/infer_results/sota_dev_bird_output.json"
# OUTPUT_PATH="/volume/pt-coder/users/hxyan/agentic-sql/SkyRL/eval/eval_results/output-sft-agentic-step110.json"
OUTPUT_PATH="/volume/pt-coder/users/hxyan/agentic-sql/eval/outputs/infer_results/sota_dev_bird_output.json"
MODE=greedy_search
NUM_GPUS=8
# Inference config
MAX_TURNS=6
TEMPERATURE=0.8
TOP_P=0.7
TOP_K=50
TP_SIZE=1

# echo "=== Running Inference ==="
# python3 agentic_infer.py \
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
python3 evaluate_bird_agentic.py \
    --input_path "$OUTPUT_PATH" \
    --db_path "$DB_PATH" \
    --mode $MODE


