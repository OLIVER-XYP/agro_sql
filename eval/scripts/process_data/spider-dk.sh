#!/bin/bash
  set -x
  # Java 21 环境配置
  export JAVA_HOME=/usr/lib/jvm/java-21-openjdk-amd64
  export JVM_PATH=$JAVA_HOME/lib/server/libjvm.so
  export LD_LIBRARY_PATH=$JAVA_HOME/lib/server:$LD_LIBRARY_PATH
  export PATH=$JAVA_HOME/bin:$PATH

  # 清除之前的 JAVA_TOOL_OPTIONS
  unset JAVA_TOOL_OPTIONS

  ROOT_DIR="/volume/pt-coder/users/hxyan/agentic-sql/eval"
  INPUT_PATH="$ROOT_DIR/data/Spider-DK/Spider-DK.json"
  OUTPUT_PATH="$ROOT_DIR/data/processed_dev_spider_dk.json"
  MODEL_PATH="$ROOT_DIR/checkpoints/skyrl_sql_7B_hf_model/global_step_10000/policy"      
  DB_PATH="$ROOT_DIR/data/Spider-DK/database"
  TABLES_PATH="$ROOT_DIR/data/Spider-DK/tables.json"
  TEMPLATE_DIR="$ROOT_DIR/prompt_template"
  DB_CONTENT_INDEX_PATH="$ROOT_DIR/data/Spider-DK/db_contents_index"

  echo "========== PROCESS DATASET START =========="
  python3 process_dataset.py \
      --input_data_file "$INPUT_PATH" \
      --output_data_file "$OUTPUT_PATH" \
      --db_path "$DB_PATH" \
      --tables "$TABLES_PATH" \
      --source spider_dk \
      --template_dir "$TEMPLATE_DIR" \
      --value_limit_num 2 \
      --db_content_index_path "$DB_CONTENT_INDEX_PATH"

  echo "Processed data saved to $OUTPUT_PATH"
  echo "========== PROCESS DATASET END =========="