
#!/bin/bash
ROOT_DIR="/volume/pt-coder/users/hxyan/agentic-sql"
EVAL_DIR="/volume/pt-coder/users/hxyan/agentic-sql/eval"
DATA_DIR="/volume/pt-coder/users/hxyan/agentic-sql/eval/data"
# Model path
DB_PATH="$DATA_DIR/spider/database"
# Data path
DATA_PATH="$DATA_DIR/dev_spider_realistic.json"
GOLD_PATH="$DATA_DIR/spider-realistic/spider_realistic_gold.sql"
# Output directory
OUTPUT_PATH="$EVAL_DIR/outputs/infer_results/gpt5.2_dev_spider-realistic_output.json"

MODE=greedy_search
# NUM_GPUS=8
# Inference config
# BASE_URL=https://api.siliconflow.cn/v1
# MODEL=deepseek-ai/DeepSeek-V3.2
# KEY=sk-fjseikzzssoklrdwibkgngdznxaefprsissqemgwfbskmrke
BASE_URL=https://aihubmix.com/v1
MODEL=gpt-5.2
KEY=sk-BFZfDHa69XQcBVFc96DbE1DfB5E54f3bA979Bb7005FcA4B0
CONCURRENCY=32
TEMPERATURE=0.7

echo "=== Running Inference ==="
python3 infer.py \
    --input_file "$DATA_PATH" \
    --output_file "$OUTPUT_PATH" \
    --temperature $TEMPERATURE \
    --n 1 \
    --backend openai \
    --api_base_url $BASE_URL \
    --api_key $KEY \
    --api_model $MODEL \
    --concurrent_requests $CONCURRENCY


echo "=== Running Evaluation ==="
python3 evaluate_spider.py \
    --pred "$OUTPUT_PATH" \
    --gold "$GOLD_PATH" \
    --db_path "$DB_PATH" \
    --mode $MODE
