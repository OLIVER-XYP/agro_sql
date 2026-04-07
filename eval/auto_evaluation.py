"""
Auto evaluation for multi-turn agentic text2sql.

Supports multi-checkpoint evaluation with three modes:
- greedy_search: Single prediction with temperature=0.0
- major_voting: Multiple predictions with majority voting
- pass@k: Check if any of k predictions is correct

Usage:
    python auto_evaluation.py \
        --output_ckpt_dir /path/to/checkpoints \
        --multiple_models \
        --source bird \
        --input_file /path/to/processed_data.json \
        --db_path /path/to/databases \
        --eval_name bird_dev
"""

import os
import json
import argparse
import evaluate_bird
import evaluate_spider2
import evaluate_spider
import matplotlib.pyplot as plt
from tqdm import tqdm


def visualize(eval_name, acc_dict, ylabel, file_path):
    plt.figure(figsize=(10, 6))

    ckpt_ids = list(range(len(acc_dict)))
    values = list(acc_dict.values())

    plt.plot(ckpt_ids, values, marker='o', linestyle='-', label="EX")

    plt.title(eval_name)
    plt.xlabel('ckpt-id')
    plt.ylabel(ylabel)
    plt.grid(True)
    plt.legend()

    plt.savefig(file_path)
    plt.close()


def save_evaluation_results(file_path, acc_dict):
    with open(file_path, "w", encoding="utf-8") as f:
        f.write(json.dumps(acc_dict, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Auto evaluation for multi-turn agentic text2sql")
    parser.add_argument("--output_ckpt_dir", type=str, default="./ckpts",
                       help="Checkpoint directory or model path")
    parser.add_argument('--multiple_models', action='store_true',
                       help='Evaluate multiple models from a folder')
    parser.add_argument("--source", type=str, default="bird",
                       choices=["spider", "bird", "spider2.0"],
                       help="Dataset source type")

    parser.add_argument("--visible_devices", type=str, default="0,1",
                       help="CUDA visible devices")
    parser.add_argument("--input_file", type=str, required=True,
                       help="Input file path (processed prompts from process_dataset.py)")
    parser.add_argument("--eval_name", type=str, required=True,
                       help="Name of the evaluation set")
    parser.add_argument("--tensor_parallel_size", type=int, default=1,
                       help="Tensor parallel size for vLLM")
    parser.add_argument("--n", type=int, default=16,
                       help="Number of samples for sampling mode")
    parser.add_argument("--max_turns", type=int, default=6,
                       help="Maximum turns for multi-turn inference")
    parser.add_argument("--max_tokens", type=int, default=3000,
                       help="Maximum tokens per generation")

    parser.add_argument("--gold_file", type=str,
                       help="Gold SQL file path (for Spider: sql\\tdb_id format)")
    parser.add_argument("--db_path", type=str, required=True,
                       help="Database path")
    # Spider2.0 specific
    parser.add_argument("--gold_result_dir", type=str,
                       help="Gold execution result directory (required by Spider2.0)")
    parser.add_argument("--eval_standard", type=str,
                       help="Evaluation standard jsonl file (required by Spider2.0)")

    opt = parser.parse_args()
    print(opt)

    assert opt.source in ["spider", "bird", "spider2.0"]

    if opt.multiple_models:
        ckpt_ids = os.listdir(opt.output_ckpt_dir)
        ckpt_ids = sorted(ckpt_ids, key=lambda x: int(x.split("-")[1]))
        print(ckpt_ids)
    else:
        ckpt_ids = [""]

    greedy_search_acc_dict = dict()
    pass_at_k_acc_dict = dict()
    major_voting_acc_dict = dict()

    os.makedirs(os.path.join("results", opt.eval_name), exist_ok=True)
    os.makedirs(os.path.join("evaluation_results", opt.eval_name), exist_ok=True)

    for ckpt_id in tqdm(ckpt_ids):
        print("Evaluating ckpt:", ckpt_id)

        if ckpt_id not in greedy_search_acc_dict.keys():
            # greedy decoding with multi-turn inference
            gs_pred_file = f"results/{opt.eval_name}/greedy_search_{ckpt_id}.json"
            model_path = os.path.join(opt.output_ckpt_dir, ckpt_id) if ckpt_id else opt.output_ckpt_dir
            greedy_search_cmd = f"CUDA_VISIBLE_DEVICES={opt.visible_devices} python infer.py \
                --model_path {model_path} \
                --input_path {opt.input_file} \
                --output_path {gs_pred_file} \
                --db_path {opt.db_path} \
                --tensor_parallel_size {opt.tensor_parallel_size} \
                --max_turns {opt.max_turns} \
                --max_tokens {opt.max_tokens} \
                --n 1 \
                --temperature 0.0"
            os.system(greedy_search_cmd)

            # evaluate greedy search
            if opt.source == "spider2.0":
                gs_acc, _ = evaluate_spider2.evaluate(
                    "greedy_search", opt.gold_result_dir, opt.eval_standard,
                    opt.gold_file, gs_pred_file, opt.db_path, save_pred_sqls=True
                )
            elif opt.source == "bird":
                gs_acc = evaluate_bird.run_greedy_search(
                    json.load(open(gs_pred_file)), opt.db_path, num_workers=16
                )
            elif opt.source == "spider":
                gs_acc = evaluate_spider.run_spider_eval(
                    opt.gold_file, gs_pred_file, opt.db_path, "greedy_search"
                )

            greedy_search_acc_dict[ckpt_id] = gs_acc
            print(greedy_search_acc_dict)
            visualize(opt.eval_name, greedy_search_acc_dict, "greedy_search",
                os.path.join("evaluation_results", opt.eval_name, "greedy_search.png"))
            save_evaluation_results(
                os.path.join("evaluation_results", opt.eval_name, "greedy_search.json"),
                greedy_search_acc_dict
            )
        else:
            print(f"skip {ckpt_id} greedy search")

        if ckpt_id not in major_voting_acc_dict.keys():
            # sampling with multi-turn inference
            sampling_pred_file = f"results/{opt.eval_name}/sampling_{ckpt_id}.json"
            model_path = os.path.join(opt.output_ckpt_dir, ckpt_id) if ckpt_id else opt.output_ckpt_dir
            sampling_cmd = f"CUDA_VISIBLE_DEVICES={opt.visible_devices} python infer.py \
                --model_path {model_path} \
                --input_path {opt.input_file} \
                --output_path {sampling_pred_file} \
                --db_path {opt.db_path} \
                --tensor_parallel_size {opt.tensor_parallel_size} \
                --max_turns {opt.max_turns} \
                --max_tokens {opt.max_tokens} \
                --n {opt.n} \
                --temperature 0.6"
            os.system(sampling_cmd)

            # evaluate pass@k (not for spider variants)
            if opt.source in ["bird", "spider2.0"]:
                if opt.source == "spider2.0":
                    pass_at_k_acc, _ = evaluate_spider2.evaluate(
                        "pass@k", opt.gold_result_dir, opt.eval_standard,
                        opt.gold_file, sampling_pred_file, opt.db_path
                    )
                elif opt.source == "bird":
                    pass_at_k_acc = evaluate_bird.run_pass_at_k(
                        json.load(open(sampling_pred_file)), opt.db_path, num_workers=16
                    )
                pass_at_k_acc_dict[ckpt_id] = pass_at_k_acc
                print(pass_at_k_acc_dict)
                visualize(opt.eval_name, pass_at_k_acc_dict, "pass_at_k",
                    os.path.join("evaluation_results", opt.eval_name, "pass_at_k.png"))
                save_evaluation_results(
                    os.path.join("evaluation_results", opt.eval_name, "pass_at_k.json"),
                    pass_at_k_acc_dict
                )

            # evaluate major voting
            if opt.source == "spider2.0":
                major_voting_acc, _ = evaluate_spider2.evaluate(
                    "major_voting", opt.gold_result_dir, opt.eval_standard,
                    opt.gold_file, sampling_pred_file, opt.db_path, save_pred_sqls=True
                )
            elif opt.source == "bird":
                major_voting_acc = evaluate_bird.run_major_voting(
                    json.load(open(sampling_pred_file)), opt.db_path, num_workers=16
                )
            else:  # spider
                major_voting_acc = evaluate_spider.run_spider_eval(
                    opt.gold_file, sampling_pred_file, opt.db_path, "major_voting"
                )

            major_voting_acc_dict[ckpt_id] = major_voting_acc
            print(major_voting_acc_dict)
            visualize(opt.eval_name, major_voting_acc_dict, "major_voting",
                os.path.join("evaluation_results", opt.eval_name, "major_voting.png"))
            save_evaluation_results(
                os.path.join("evaluation_results", opt.eval_name, "major_voting.json"),
                major_voting_acc_dict
            )
        else:
            print(f"skip {ckpt_id} pass at k and major voting")