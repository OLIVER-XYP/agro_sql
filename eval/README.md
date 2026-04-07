# Multi-Turn Agentic Text2SQL Evaluation

本目录支持多数据集的 multi-turn agentic text2sql 推理和评估。

## 支持的数据集

| 数据集 | source 参数 | 评估器 | Gold SQL 来源 |
|--------|------------|--------|--------------|
| Spider | spider | evaluate_spider.py | `dev_gold.sql` (sql\tdb_id 格式) |
| Spider-DK | spider | evaluate_spider.py | `spider_dk_gold.sql` |
| Spider-Realistic | spider | evaluate_spider.py | `spider_realistic_gold.sql` |
| Spider-Syn | spider | evaluate_spider.py | `spider_syn_gold.sql` |
| BIRD | bird | evaluate_bird.py | JSON 中的 `SQL` 字段 |
| EHRSQL | bird | evaluate_bird.py | JSON 中的 `query` 字段 |
| ScienceBenchmark | bird | evaluate_bird.py | JSON 中的 `query` 字段 |
| Spider2.0 | spider2.0 | evaluate_spider2.py | 预计算的 gold_exec_result |

## 目录结构

```
eval/
├── prompt_template/
│   ├── system_prompt_template.txt    # System prompt 模板
│   └── user_prompt_template.txt      # User prompt 模板
├── process_dataset.py                # Step 1: 生成 multi-turn prompt
├── infer.py                          # Step 2: Multi-turn 推理
├── evaluate_bird.py                  # Step 3: BIRD/EHRSQL/ScienceBenchmark 评估
├── evaluate_spider.py                # Step 3: Spider 系列评估
├── evaluate_spider2.py               # Step 3: Spider2.0 评估
├── auto_evaluation.py                # 自动化多 checkpoint 评估
└── test_suite_sql_eval/              # Spider 评估工具
```

## 数据库路径结构

所有数据集使用统一的数据库路径结构：
```
{db_path}/{db_id}/{db_id}.sqlite
```

---

## 手动评估流程

### Step 1: 生成 Prompt (process_dataset.py)

将原始数据集转换为 multi-turn prompt 格式。

**输出格式**:
```json
[
  {
    "db_id": "database_id",
    "prompt": [
      {"role": "system", "content": "<system_prompt>"},
      {"role": "user", "content": "<user_prompt>"}
    ],
    "sql": "<gold_sql>"
  }
]
```

#### BIRD

```bash
python process_dataset.py \
    --input_data_file /path/to/bird/dev.json \
    --output_data_file ./data/bird_dev_processed.json \
    --db_path /path/to/bird/databases \
    --tables /path/to/bird/tables.json \
    --source bird
```

#### Spider

```bash
python process_dataset.py \
    --input_data_file /path/to/spider/dev.json \
    --output_data_file ./data/spider_dev_processed.json \
    --db_path /path/to/spider/database \
    --tables /path/to/spider/tables.json \
    --source spider
```

#### Spider-DK

```bash
python process_dataset.py \
    --input_data_file /path/to/spider_dk/Spider-DK.json \
    --output_data_file ./data/spider_dk_processed.json \
    --db_path /path/to/spider/database \
    --tables /path/to/spider/tables.json \
    --source spider_dk
```

#### Spider-Realistic

```bash
python process_dataset.py \
    --input_data_file /path/to/spider_realistic/spider-realistic.json \
    --output_data_file ./data/spider_realistic_processed.json \
    --db_path /path/to/spider/database \
    --tables /path/to/spider/tables.json \
    --source spider_realistic
```

#### Spider-Syn

```bash
python process_dataset.py \
    --input_data_file /path/to/spider_syn/dev.json \
    --output_data_file ./data/spider_syn_processed.json \
    --db_path /path/to/spider/database \
    --tables /path/to/spider/tables.json \
    --source spider_syn
```

#### EHRSQL

```bash
python process_dataset.py \
    --input_data_file /path/to/ehrsql/dev.json \
    --output_data_file ./data/ehrsql_dev_processed.json \
    --db_path /path/to/ehrsql/databases \
    --tables /path/to/ehrsql/tables.json \
    --source ehrsql
```

#### ScienceBenchmark

```bash
python process_dataset.py \
    --input_data_file /path/to/sciencebenchmark/dev.json \
    --output_data_file ./data/sciencebenchmark_dev_processed.json \
    --db_path /path/to/sciencebenchmark/databases \
    --tables /path/to/sciencebenchmark/tables.json \
    --source sciencebenchmark
```

#### Spider2.0

```bash
python process_dataset.py \
    --input_data_file /path/to/spider2.0/test.json \
    --output_data_file ./data/spider2_test_processed.json \
    --db_path /path/to/spider2.0/databases \
    --tables /path/to/spider2.0/tables.json \
    --source spider2.0
```

**可选参数**:
- `--value_limit_num`: 每列采样的示例值数量 (默认: 2)
- `--db_content_index_path`: BM25 索引路径，用于值检索 (可选)

---

### Step 2: Multi-Turn 推理 (infer.py)

使用 vLLM 进行 multi-turn agentic 推理。

**输出格式**:
```json
[
  {
    "db_id": "database_id",
    "prompt": [...],
    "sql": "<gold_sql>",
    "responses": ["<full_response_1>", "<full_response_2>", ...],
    "pred_sqls": ["<extracted_sql_1>", "<extracted_sql_2>", ...]
  }
]
```

#### Greedy Search (n=1, temperature=0.0)

```bash
CUDA_VISIBLE_DEVICES=0,1 python infer.py \
    --model_path /path/to/model \
    --input_path ./data/bird_dev_processed.json \
    --output_path ./results/bird_dev_greedy.json \
    --db_path /path/to/bird/databases \
    --max_turns 6 \
    --max_tokens 3000 \
    --n 1 \
    --temperature 0.0 \
    --tensor_parallel_size 2
```

#### Sampling (n=16, temperature=0.6)

```bash
CUDA_VISIBLE_DEVICES=0,1 python infer.py \
    --model_path /path/to/model \
    --input_path ./data/bird_dev_processed.json \
    --output_path ./results/bird_dev_sampling.json \
    --db_path /path/to/bird/databases \
    --max_turns 6 \
    --max_tokens 3000 \
    --n 16 \
    --temperature 0.6 \
    --tensor_parallel_size 2
```

#### Multi-GPU 数据并行

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 python infer.py \
    --model_path /path/to/model \
    --input_path ./data/bird_dev_processed.json \
    --output_path ./results/bird_dev_greedy.json \
    --db_path /path/to/bird/databases \
    --max_turns 6 \
    --n 1 \
    --temperature 0.0 \
    --num_gpus 4 \
    --tp_per_instance 1
```

**参数说明**:
| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--model_path` | 模型路径 | 必填 |
| `--input_path` | 输入文件 (process_dataset 输出) | 必填 |
| `--output_path` | 输出文件 | 必填 |
| `--db_path` | 数据库根目录 | 必填 |
| `--max_turns` | 最大交互轮数 | 6 |
| `--max_tokens` | 每轮最大生成 token 数 | 3000 |
| `--n` | 每个问题的采样数 | 1 |
| `--temperature` | 采样温度 | 0.6 |
| `--top_p` | Top-p 采样 | 0.95 |
| `--tensor_parallel_size` | 单 GPU 模式的 TP 大小 | 1 |
| `--num_gpus` | 多 GPU 模式的 GPU 数量 | 1 |
| `--tp_per_instance` | 每个 vLLM 实例的 TP 大小 | 1 |
| `--gpu_memory_utilization` | GPU 显存利用率 | 0.95 |

---

### Step 3: 评估

根据数据集类型选择对应的评估器。

#### BIRD / EHRSQL / ScienceBenchmark

```bash
# Greedy Search
python evaluate_bird.py \
    --input_path ./results/bird_dev_greedy.json \
    --db_path /path/to/bird/databases \
    --mode greedy_search

# Major Voting
python evaluate_bird.py \
    --input_path ./results/bird_dev_sampling.json \
    --db_path /path/to/bird/databases \
    --mode major_voting

# Pass@k
python evaluate_bird.py \
    --input_path ./results/bird_dev_sampling.json \
    --db_path /path/to/bird/databases \
    --mode pass@k
```

#### Spider / Spider-DK / Spider-Realistic / Spider-Syn

```bash
# Greedy Search
python evaluate_spider.py \
    --pred ./results/spider_dev_greedy.json \
    --gold /path/to/spider/dev_gold.sql \
    --db_path /path/to/spider/database \
    --mode greedy_search

# Major Voting
python evaluate_spider.py \
    --pred ./results/spider_dev_sampling.json \
    --gold /path/to/spider/dev_gold.sql \
    --db_path /path/to/spider/database \
    --mode major_voting

# Pass@k
python evaluate_spider.py \
    --pred ./results/spider_dev_sampling.json \
    --gold /path/to/spider/dev_gold.sql \
    --db_path /path/to/spider/database \
    --mode pass@k
```

**Gold 文件格式** (sql\tdb_id):
```
SELECT * FROM table WHERE id = 1	database_name
SELECT name FROM users	another_db
```

#### Spider2.0

```bash
# Greedy Search
python evaluate_spider2.py \
    --pred ./results/spider2_test_greedy.json \
    --gold /path/to/spider2.0/test.json \
    --gold_result_dir /path/to/spider2.0/gold_exec_result \
    --eval_standard /path/to/spider2.0/spider2lite_eval.jsonl \
    --db_path /path/to/spider2.0/databases \
    --mode greedy_search

# Major Voting
python evaluate_spider2.py \
    --pred ./results/spider2_test_sampling.json \
    --gold /path/to/spider2.0/test.json \
    --gold_result_dir /path/to/spider2.0/gold_exec_result \
    --eval_standard /path/to/spider2.0/spider2lite_eval.jsonl \
    --db_path /path/to/spider2.0/databases \
    --mode major_voting

# Pass@k
python evaluate_spider2.py \
    --pred ./results/spider2_test_sampling.json \
    --gold /path/to/spider2.0/test.json \
    --gold_result_dir /path/to/spider2.0/gold_exec_result \
    --eval_standard /path/to/spider2.0/spider2lite_eval.jsonl \
    --db_path /path/to/spider2.0/databases \
    --mode pass@k
```

---

## 自动化评估 (auto_evaluation.py)

支持多 checkpoint 自动评估，包含推理和评估两个阶段。

### 单模型评估

```bash
python auto_evaluation.py \
    --output_ckpt_dir /path/to/model \
    --source bird \
    --input_file ./data/bird_dev_processed.json \
    --db_path /path/to/bird/databases \
    --eval_name bird_dev \
    --visible_devices 0,1 \
    --tensor_parallel_size 2 \
    --n 16
```

### 多 Checkpoint 评估

```bash
python auto_evaluation.py \
    --output_ckpt_dir /path/to/checkpoints \
    --multiple_models \
    --source bird \
    --input_file ./data/bird_dev_processed.json \
    --db_path /path/to/bird/databases \
    --eval_name bird_dev_multi_ckpt \
    --visible_devices 0,1,2,3 \
    --tensor_parallel_size 2 \
    --n 16
```

### Spider2.0 自动评估

```bash
python auto_evaluation.py \
    --output_ckpt_dir /path/to/model \
    --source spider2.0 \
    --input_file ./data/spider2_test_processed.json \
    --db_path /path/to/spider2.0/databases \
    --gold_file /path/to/spider2.0/test.json \
    --gold_result_dir /path/to/spider2.0/gold_exec_result \
    --eval_standard /path/to/spider2.0/spider2lite_eval.jsonl \
    --eval_name spider2_test \
    --visible_devices 0,1
```

**输出**:
- `results/{eval_name}/`: 推理结果文件
- `evaluation_results/{eval_name}/`: 评估结果 JSON 和可视化图表

---

## 完整示例: BIRD Dev 评估

```bash
# Step 1: 生成 Prompt
python process_dataset.py \
    --input_data_file /data/bird/dev.json \
    --output_data_file ./data/bird_dev_processed.json \
    --db_path /data/bird/databases \
    --tables /data/bird/tables.json \
    --source bird

# Step 2: Greedy Search 推理
CUDA_VISIBLE_DEVICES=0,1 python infer.py \
    --model_path /models/text2sql-7b \
    --input_path ./data/bird_dev_processed.json \
    --output_path ./results/bird_dev_greedy.json \
    --db_path /data/bird/databases \
    --max_turns 6 \
    --n 1 \
    --temperature 0.0 \
    --tensor_parallel_size 2

# Step 3: 评估
python evaluate_bird.py \
    --input_path ./results/bird_dev_greedy.json \
    --db_path /data/bird/databases \
    --mode greedy_search
```

---

## 注意事项

1. **SQL 提取回退机制**: 如果模型未生成 `<solution>` 标签，评估器会从 `responses` 中提取最后一个 `<sql>...</sql>` 块作为预测 SQL。

2. **数据库路径**: 确保所有数据库文件遵循 `{db_path}/{db_id}/{db_id}.sqlite` 的目录结构。

3. **Multi-turn 交互**: 模型会在 `<sql>` 标签后收到执行结果的 `<observation>`，直到生成 `<solution>` 标签或达到最大轮数。

4. **评估模式**:
   - `greedy_search`: 使用第一个预测 (n=1)
   - `major_voting`: 执行所有预测，按执行结果投票
   - `pass@k`: 任意一个预测正确即算正确
