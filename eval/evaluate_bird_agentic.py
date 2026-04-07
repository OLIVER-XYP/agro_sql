"""
Evaluate text2sql predictions for BIRD, EHRSQL, ScienceBenchmark datasets.

Supports three evaluation modes:
- greedy_search: Evaluate only the first prediction (pred_sqls[0])
- major_voting: Execute all predictions, vote by execution results
- pass@k: Check if any prediction is correct

Metrics:
- Accuracy (EX): Execution result match
- Executable: SQL can run without errors
- VES: Valid Efficiency Score = sqrt(gold_time / pred_time) * 100

Usage:
    python eval/evaluate_bird.py \
        --input_path /path/to/infer_output.json \
        --db_path /path/to/db \
        --mode greedy_search
"""

import argparse
import json
import math
import os
import random
import re
import sqlite3
import time
from concurrent.futures import ProcessPoolExecutor
from typing import List, Dict, Optional, Tuple

from tqdm import tqdm

random.seed(42)


def get_sql_with_fallback(pred_sql: Optional[str], response: Optional[str]) -> Optional[str]:
    """
    Get SQL with fallback extraction from response.

    If pred_sql is empty or None, extract the last <sql>...</sql> block from response.
    This handles cases where <solution> tag was not generated but <sql> tags exist.

    Args:
        pred_sql: The pre-extracted SQL (may be None)
        response: The full response text

    Returns:
        The SQL string, or None if not found
    """
    if pred_sql:
        return pred_sql

    if response:
        blocks = re.findall(r"<sql>(.*?)</sql>", response, re.DOTALL)
        if blocks:
            return blocks[-1].strip()

    return None


def execute_sql_single(db_file: str, sql: str, timeout: int = 30) -> Tuple[Optional[frozenset], int, float]:
    """Execute SQL and return (result_set, status, exec_time).

    Status: 1 = success, 0 = error, -1 = timeout
    exec_time: execution time in seconds (0 if failed)
    """
    conn = None
    try:
        conn = sqlite3.connect(db_file, timeout=timeout)
        start_time = time.time()

        def progress_handler():
            if time.time() - start_time > timeout:
                return 1
            return 0

        conn.set_progress_handler(progress_handler, 1000)
        cursor = conn.cursor()
        conn.execute("BEGIN TRANSACTION;")
        cursor.execute(sql)
        result = frozenset(cursor.fetchall())
        exec_time = time.time() - start_time
        conn.rollback()
        return result, 1, exec_time
    except sqlite3.OperationalError as e:
        if "interrupt" in str(e).lower():
            return None, -1, 0.0  # timeout
        return None, 0, 0.0
    except:
        return None, 0, 0.0
    finally:
        if conn:
            try:
                conn.rollback()
                conn.close()
            except:
                pass


def compute_time_ratio(db_file: str, pred_sql: str, gold_sql: str, iterate_num: int = 10) -> float:
    """
    Compute time ratio for VES calculation.

    Returns: gold_time / pred_time ratio (0 if failed)
    """
    def clean_abnormal(diff_list: List[float], threshold: float = 1.5) -> List[float]:
        """Remove outliers from time ratio list."""
        if not diff_list:
            return []
        avg = sum(diff_list) / len(diff_list)
        std = (sum((x - avg) ** 2 for x in diff_list) / len(diff_list)) ** 0.5
        if std == 0:
            return diff_list
        return [x for x in diff_list if abs(x - avg) <= threshold * std]

    try:
        conn = sqlite3.connect(db_file, timeout=30)
        diff_list = []

        for _ in range(iterate_num):
            # Execute pred SQL
            start_time = time.time()
            cursor = conn.cursor()
            cursor.execute(pred_sql)
            cursor.fetchall()
            pred_time = time.time() - start_time

            # Execute gold SQL
            start_time = time.time()
            cursor = conn.cursor()
            cursor.execute(gold_sql)
            cursor.fetchall()
            gold_time = time.time() - start_time

            if pred_time > 0:
                diff_list.append(gold_time / pred_time)

        conn.close()

        if diff_list:
            processed_diff_list = clean_abnormal(diff_list)
            if processed_diff_list:
                return sum(processed_diff_list) / len(processed_diff_list)
        return 0.0
    except:
        return 0.0


def compute_ves(time_ratios: List[float]) -> float:
    """
    Compute VES (Valid Efficiency Score).
    VES = sum(sqrt(time_ratio) * 100) / num_queries
    """
    if not time_ratios:
        return 0.0
    total = sum(math.sqrt(r) * 100 for r in time_ratios)
    return total / len(time_ratios)


def execute_sql_for_voting(args) -> Dict:
    """Execute SQL for major voting. Returns dict with execution result."""
    idx, db_file, sql = args
    result, status, exec_time = execute_sql_single(db_file, sql, timeout=10)
    return {
        "idx": idx,
        "db_file": db_file,
        "sql": sql,
        "query_result": result,
        "valid": 1 if status == 1 else 0,
        "exec_time": exec_time
    }


def evaluate_single_greedy(args):
    """Evaluate single sample for greedy_search mode."""
    db_file, pred_sql, gold_sql = args
    result = {"correct": 0, "executable": 0, "time_ratio": 0.0}

    if not pred_sql or not gold_sql:
        return result

    pred_result, pred_status, _ = execute_sql_single(db_file, pred_sql, timeout=30)
    if pred_status != 1:
        return result

    result["executable"] = 1

    gold_result, gold_status, _ = execute_sql_single(db_file, gold_sql, timeout=30)
    if gold_status != 1:
        return result

    if pred_result == gold_result:
        result["correct"] = 1
        # Compute time ratio for VES only when correct
        result["time_ratio"] = compute_time_ratio(db_file, pred_sql, gold_sql)

    return result


def evaluate_single_correctness(args) -> int:
    """Evaluate single sample, return 1 if correct, 0 otherwise."""
    db_file, pred_sql, gold_sql = args

    if not pred_sql or not gold_sql:
        return 0

    pred_result, pred_status, _ = execute_sql_single(db_file, pred_sql, timeout=30)
    if pred_status != 1:
        return 0

    gold_result, gold_status, _ = execute_sql_single(db_file, gold_sql, timeout=30)
    if gold_status != 1:
        return 0

    return 1 if pred_result == gold_result else 0


def major_voting(
    execution_results: List[Dict],
    n_samples: int,
    return_random_when_all_invalid: bool = True
) -> List[str]:
    """
    Perform major voting on execution results.

    Following bird-spider's self-consistency logic:
    - Filter out empty results when non-empty results exist
    - Only use empty results for voting when all results are empty

    Args:
        execution_results: List of execution results, sorted by idx
        n_samples: Number of samples per question
        return_random_when_all_invalid: If True, return a random SQL when all are invalid

    Returns:
        List of voted SQL predictions (one per question)
    """
    voted_sqls = []
    num_questions = len(execution_results) // n_samples
    empty_result = frozenset()

    for q_idx in range(num_questions):
        start_idx = q_idx * n_samples
        end_idx = start_idx + n_samples
        question_results = execution_results[start_idx:end_idx]

        # Check if all predictions are invalid
        valid_count = sum(r["valid"] for r in question_results)
        if valid_count == 0:
            if return_random_when_all_invalid:
                voted_sql = random.choice(question_results)["sql"]
            else:
                voted_sql = None
            voted_sqls.append(voted_sql)
            continue

        # Separate empty and non-empty results
        result_to_sqls = {}
        for r in question_results:
            if r["valid"] == 1:
                query_result = r["query_result"]
                if query_result not in result_to_sqls:
                    result_to_sqls[query_result] = []
                result_to_sqls[query_result].append(r["sql"])

        # Filter out empty results if non-empty results exist (bird-spider logic)
        non_empty_results = {r: sqls for r, sqls in result_to_sqls.items() if r != empty_result}
        if non_empty_results:
            voting_results = non_empty_results
        else:
            voting_results = result_to_sqls

        # Count votes and find the SQL with max votes
        vote_counts = {r: len(sqls) for r, sqls in voting_results.items()}
        max_result = max(vote_counts.keys(), key=lambda x: vote_counts[x])
        voted_sql = voting_results[max_result][0]  # Take the first SQL with max votes
        voted_sqls.append(voted_sql)

    return voted_sqls


def get_db_file(db_path: str, db_id: str) -> str:
    """Get database file path with unified structure: {db_path}/{db_id}/{db_id}.sqlite"""
    return os.path.join(db_path, db_id, f"{db_id}.sqlite")


def run_greedy_search(data: List[Dict], db_path: str, num_workers: int):
    """Run greedy search evaluation (use first prediction)."""
    print("Mode: greedy_search")
    print(f"Evaluating {len(data)} samples...")

    eval_args = []
    for sample in data:
        db_id = sample["db_id"]
        db_file = get_db_file(db_path, db_id)

        pred_sqls = sample.get("pred_sqls", [])
        responses = sample.get("responses", [])

        raw_pred_sql = pred_sqls[0] if pred_sqls else None
        response = responses[0] if responses else ""
        pred_sql = get_sql_with_fallback(raw_pred_sql, response)

        gold_sql = sample.get("sql")
        eval_args.append((db_file, pred_sql, gold_sql))

    results = []
    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        for result in tqdm(executor.map(evaluate_single_greedy, eval_args),
                          total=len(eval_args), desc="Evaluating"):
            results.append(result)

    total = len(results)
    correct = sum(r["correct"] for r in results)
    executable = sum(r["executable"] for r in results)
    time_ratios = [r["time_ratio"] for r in results]
    ves = compute_ves(time_ratios)

    print(f"\n{'='*50}")
    print(f"Results (greedy_search):")
    if total > 0:
        print(f"  Accuracy (EX):   {correct/total:.2%} ({correct}/{total})")
        print(f"  Executable:      {executable/total:.2%} ({executable}/{total})")
        print(f"  VES:             {ves:.2f}")
    else:
        print("  No samples to evaluate.")
    print(f"{'='*50}")

    return correct / total if total > 0 else 0


def run_major_voting(data: List[Dict], db_path: str, num_workers: int):
    """Run major voting evaluation."""
    print("Mode: major_voting")

    # Get n_samples from first sample and verify consistency
    n_samples = len(data[0].get("pred_sqls", []))
    for i, sample in enumerate(data):
        sample_len = len(sample.get("pred_sqls", []))
        if sample_len != n_samples:
            raise ValueError(
                f"Inconsistent pred_sqls length: sample 0 has {n_samples}, "
                f"but sample {i} has {sample_len}. All samples must have the same number of predictions."
            )

    print(f"n_samples per question: {n_samples}")
    print(f"Evaluating {len(data)} questions...")

    # Step 1: Execute all predictions
    exec_args = []
    for q_idx, sample in enumerate(data):
        db_id = sample["db_id"]
        db_file = get_db_file(db_path, db_id)

        pred_sqls = sample.get("pred_sqls", [])
        responses = sample.get("responses", [])
        for s_idx in range(n_samples):
            raw_pred_sql = pred_sqls[s_idx] if s_idx < len(pred_sqls) else None
            response = responses[s_idx] if s_idx < len(responses) else ""
            pred_sql = get_sql_with_fallback(raw_pred_sql, response)
            global_idx = q_idx * n_samples + s_idx
            exec_args.append((global_idx, db_file, pred_sql))

    print(f"Executing {len(exec_args)} SQL predictions...")
    execution_results = []
    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        for result in tqdm(executor.map(execute_sql_for_voting, exec_args),
                          total=len(exec_args), desc="Executing SQLs"):
            execution_results.append(result)

    # Sort by idx
    execution_results = sorted(execution_results, key=lambda x: x["idx"])

    # Step 2: Perform major voting (with empty result filtering)
    voted_sqls = major_voting(execution_results, n_samples)
    print(f"Voted {len(voted_sqls)} predictions")

    # Step 3: Evaluate voted predictions
    eval_args = []
    for sample, voted_sql in zip(data, voted_sqls):
        db_id = sample["db_id"]
        db_file = get_db_file(db_path, db_id)
        gold_sql = sample.get("sql")
        eval_args.append((db_file, voted_sql, gold_sql))

    print("Evaluating voted predictions...")
    results = []
    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        for result in tqdm(executor.map(evaluate_single_greedy, eval_args),
                          total=len(eval_args), desc="Evaluating"):
            results.append(result)

    total = len(results)
    correct = sum(r["correct"] for r in results)
    executable = sum(r["executable"] for r in results)
    time_ratios = [r["time_ratio"] for r in results]
    ves = compute_ves(time_ratios)

    print(f"\n{'='*50}")
    print(f"Results (major_voting, n={n_samples}):")
    if total > 0:
        print(f"  Accuracy (EX):   {correct/total:.2%} ({correct}/{total})")
        print(f"  Executable:      {executable/total:.2%} ({executable}/{total})")
        print(f"  VES:             {ves:.2f}")
    else:
        print("  No samples to evaluate.")
    print(f"{'='*50}")

    return correct / total if total > 0 else 0


def run_pass_at_k(data: List[Dict], db_path: str, num_workers: int):
    """Run pass@k evaluation."""
    print("Mode: pass@k")

    # Get n_samples from first sample and verify consistency
    n_samples = len(data[0].get("pred_sqls", []))
    for i, sample in enumerate(data):
        sample_len = len(sample.get("pred_sqls", []))
        if sample_len != n_samples:
            raise ValueError(
                f"Inconsistent pred_sqls length: sample 0 has {n_samples}, "
                f"but sample {i} has {sample_len}. All samples must have the same number of predictions."
            )

    print(f"k (n_samples per question): {n_samples}")
    print(f"Evaluating {len(data)} questions...")

    # Evaluate each sample index separately
    all_scores = []  # List of lists: all_scores[sample_idx][question_idx] = 0/1

    for s_idx in range(n_samples):
        eval_args = []
        for sample in data:
            db_id = sample["db_id"]
            db_file = get_db_file(db_path, db_id)

            pred_sqls = sample.get("pred_sqls", [])
            responses = sample.get("responses", [])
            raw_pred_sql = pred_sqls[s_idx] if s_idx < len(pred_sqls) else None
            response = responses[s_idx] if s_idx < len(responses) else ""
            pred_sql = get_sql_with_fallback(raw_pred_sql, response)
            gold_sql = sample.get("sql")
            eval_args.append((db_file, pred_sql, gold_sql))

        scores = []
        with ProcessPoolExecutor(max_workers=num_workers) as executor:
            for score in tqdm(executor.map(evaluate_single_correctness, eval_args),
                             total=len(eval_args), desc=f"Evaluating sample {s_idx+1}/{n_samples}"):
                scores.append(score)
        all_scores.append(scores)

    # Compute pass@k: any correct prediction counts as correct
    pass_at_k_scores = []
    for q_idx in range(len(data)):
        any_correct = any(all_scores[s_idx][q_idx] for s_idx in range(n_samples))
        pass_at_k_scores.append(1 if any_correct else 0)

    total = len(pass_at_k_scores)
    correct = sum(pass_at_k_scores)

    print(f"\n{'='*50}")
    print(f"Results (pass@{n_samples}):")
    if total > 0:
        print(f"  Accuracy:        {correct/total:.2%} ({correct}/{total})")
    else:
        print("  No samples to evaluate.")
    print(f"{'='*50}")

    return correct / total if total > 0 else 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_path", type=str, required=True)
    parser.add_argument("--db_path", type=str, required=True)
    parser.add_argument("--mode", type=str, default="greedy_search",
                       choices=["greedy_search", "major_voting", "pass@k"],
                       help="Evaluation mode: greedy_search, major_voting, or pass@k")
    parser.add_argument("--num_workers", type=int, default=16)
    args = parser.parse_args()

    with open(args.input_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    print(f"Loaded {len(data)} samples")

    if args.mode == "greedy_search":
        run_greedy_search(data, args.db_path, args.num_workers)
    elif args.mode == "major_voting":
        run_major_voting(data, args.db_path, args.num_workers)
    elif args.mode == "pass@k":
        run_pass_at_k(data, args.db_path, args.num_workers)
    else:
        raise ValueError(f"Unknown mode: {args.mode}")


if __name__ == "__main__":
    main()
