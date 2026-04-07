"""
Evaluate text2sql predictions for Spider and Spider variants
(Spider-DK, Spider-Realistic, Spider-Syn).

Supports three evaluation modes:
- greedy_search: Evaluate only the first prediction (pred_sqls[0])
- major_voting: Execute all predictions, vote by execution results
- pass@k: Check if any prediction is correct

Metrics:
- Accuracy (EX): Execution result match
- Executable: SQL can run without errors
- VES: Valid Efficiency Score = sqrt(gold_time / pred_time) * 100

Gold SQL is read from gold file (format: sql\tdb_id per line).

Usage:
    python eval/evaluate_spider.py \
        --pred /path/to/infer_output.json \
        --gold /path/to/dev_gold.sql \
        --db_path /path/to/databases \
        --mode greedy_search
"""

import json
import argparse
import math
import os
import random
import re
import sqlite3
import time
import tempfile
import subprocess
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


def format_sql(sql):
    """Format SQL for evaluation."""
    if sql is None:
        return "Error SQL"

    sql = sql.strip()
    # Remove multi-line comments /* ... */
    sql = re.sub(r'/\*.*?\*/', '', sql, flags=re.DOTALL)

    # Remove single-line comments --
    sql = re.sub(r'--.*$', '', sql, flags=re.MULTILINE)

    sql = sql.replace("\n", " ").replace("\t", " ")
    sql = sql.strip()

    if sql == "":
        sql = "Error SQL"

    return sql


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


def mark_invalid_sqls(db_files: List[str], pred_sqls: List[str]) -> Tuple[List[str], int]:
    """Mark invalid SQLs as 'Error SQL' and count executable."""
    result = []
    executable_count = 0
    for db_file, sql in zip(db_files, pred_sqls):
        if sql is None:
            result.append("Error SQL")
            continue
        _, status, _ = execute_sql_single(db_file, sql, timeout=10)
        if status != 1:
            result.append("Error SQL")
        else:
            result.append(sql)
            executable_count += 1
    return result, executable_count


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


def run_spider_eval(gold_file, pred_file, db_path, mode, num_workers=16):
    """
    Run Spider evaluation using test_suite_sql_eval.

    Args:
        gold_file: Path to gold SQL file (format: sql\tdb_id per line)
        pred_file: Path to prediction JSON file
        db_path: Path to database directory
        mode: Evaluation mode (greedy_search, major_voting, pass@k)
        num_workers: Number of parallel workers

    Returns:
        Execution accuracy (float)
    """
    assert mode in ["greedy_search", "major_voting", "pass@k"]

    # Load gold SQLs and db_ids from gold file
    with open(gold_file, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    gold_sqls = [line.split("\t")[0].strip() for line in lines]
    db_ids = [line.split("\t")[1].strip() for line in lines]

    # Load predictions
    with open(pred_file, 'r', encoding='utf-8') as f:
        pred = json.load(f)

    print(f"Loaded {len(pred)} predictions, {len(gold_sqls)} gold SQLs")

    # Extract predicted SQLs with fallback
    executable_count = 0
    if mode == "greedy_search":
        pred_sqls = []
        for pred_data in pred:
            raw_pred_sql = pred_data.get("pred_sqls", [None])[0]
            response = pred_data.get("responses", [""])[0]
            pred_sql = get_sql_with_fallback(raw_pred_sql, response)
            pred_sqls.append(pred_sql)

        assert len(pred_sqls) == len(db_ids), f"Mismatch: {len(pred_sqls)} predictions vs {len(db_ids)} gold"

        # Mark invalid SQLs and count executable
        db_files = [get_db_file(db_path, db_id) for db_id in db_ids]
        pred_sqls, executable_count = mark_invalid_sqls(db_files, pred_sqls)

    elif mode == "major_voting":
        n_samples = len(pred[0].get("pred_sqls", []))
        print(f"n_samples per question: {n_samples}")

        # Execute all predictions
        exec_args = []
        for q_idx, (pred_data, db_id) in enumerate(zip(pred, db_ids)):
            db_file = get_db_file(db_path, db_id)
            pred_sqls_list = pred_data.get("pred_sqls", [])
            responses_list = pred_data.get("responses", [])

            for s_idx in range(n_samples):
                raw_pred_sql = pred_sqls_list[s_idx] if s_idx < len(pred_sqls_list) else None
                response = responses_list[s_idx] if s_idx < len(responses_list) else ""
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

        # Perform major voting (with empty result filtering)
        pred_sqls = major_voting(execution_results, n_samples, return_random_when_all_invalid=False)

        # Replace None with "Error SQL" and count executable
        final_pred_sqls = []
        for sql in pred_sqls:
            if sql:
                final_pred_sqls.append(sql)
                executable_count += 1
            else:
                final_pred_sqls.append("Error SQL")
        pred_sqls = final_pred_sqls

    elif mode == "pass@k":
        # For pass@k, evaluate each sample separately and check if any is correct
        n_samples = len(pred[0].get("pred_sqls", []))
        print(f"k (n_samples per question): {n_samples}")

        # Simplified pass@k: run greedy for each sample and aggregate
        print("Running pass@k evaluation...")
        all_correct = [0] * len(pred)

        for s_idx in range(n_samples):
            sample_pred_sqls = []
            for pred_data in pred:
                raw_pred_sql = pred_data.get("pred_sqls", [None])[s_idx] if s_idx < len(pred_data.get("pred_sqls", [])) else None
                response = pred_data.get("responses", [""])[s_idx] if s_idx < len(pred_data.get("responses", [])) else ""
                pred_sql = get_sql_with_fallback(raw_pred_sql, response)
                sample_pred_sqls.append(pred_sql)

            # Evaluate this sample
            for q_idx, (pred_sql, gold_sql, db_id) in enumerate(zip(sample_pred_sqls, gold_sqls, db_ids)):
                if all_correct[q_idx]:
                    continue  # Already correct

                db_file = get_db_file(db_path, db_id)
                if pred_sql is None:
                    continue

                pred_result, pred_status, _ = execute_sql_single(db_file, pred_sql, timeout=30)
                if pred_status != 1:
                    continue

                gold_result, gold_status, _ = execute_sql_single(db_file, gold_sql, timeout=30)
                if gold_status != 1:
                    continue

                if pred_result == gold_result:
                    all_correct[q_idx] = 1

        total = len(all_correct)
        correct = sum(all_correct)
        pass_at_k_acc = correct / total if total > 0 else 0

        print(f"\n{'='*50}")
        print(f"Results (pass@{n_samples}):")
        print(f"  Accuracy (EX):   {pass_at_k_acc:.2%} ({correct}/{total})")
        print(f"{'='*50}")

        return pass_at_k_acc

    # Format SQLs
    pred_sqls = [format_sql(sql) for sql in pred_sqls]
    assert len(pred_sqls) == len(gold_sqls), f"Mismatch: {len(pred_sqls)} predictions vs {len(gold_sqls)} gold"

    # Write predictions to temp file
    with tempfile.NamedTemporaryFile(mode="w", delete=False, suffix=".txt", encoding="utf-8") as temp_file:
        for pred_sql in pred_sqls:
            temp_file.write(pred_sql + "\n")
        temp_file_name = temp_file.name
        print(f"Temp pred file: {temp_file_name}")

    # Run evaluation using test_suite_sql_eval
    print("Running execution accuracy evaluation...")
    script_dir = os.path.dirname(os.path.abspath(__file__))
    eval_script = os.path.join(script_dir, "test_suite_sql_eval", "evaluation.py")

    cmd = f'python -u "{eval_script}" --gold "{gold_file}" --pred "{temp_file_name}" --db "{db_path}" --etype exec'
    print(f"Command: {cmd}")

    result = subprocess.run(cmd, shell=True, text=True, capture_output=True)
    stdout = result.stdout
    stderr = result.stderr

    if stderr:
        print(f"Stderr: {stderr}")

    # Parse accuracy from output
    match = re.search(r'(\d+\.\d+)\s*$', stdout.strip())
    if match:
        ex_acc = float(match.group(1))
    else:
        print(f"Could not parse accuracy from output: {stdout}")
        ex_acc = 0.0

    print(stdout)

    # Cleanup
    os.remove(temp_file_name)

    # Compute VES for correct predictions
    print("Computing VES for correct predictions...")
    db_files = [get_db_file(db_path, db_id) for db_id in db_ids]
    time_ratios = []

    for pred_sql, gold_sql, db_file in tqdm(zip(pred_sqls, gold_sqls, db_files),
                                             total=len(pred_sqls), desc="Computing VES"):
        if pred_sql == "Error SQL":
            time_ratios.append(0.0)
            continue

        # Check if correct first (quick check)
        pred_result, pred_status, _ = execute_sql_single(db_file, pred_sql, timeout=30)
        if pred_status != 1:
            time_ratios.append(0.0)
            continue

        gold_result, gold_status, _ = execute_sql_single(db_file, gold_sql, timeout=30)
        if gold_status != 1:
            time_ratios.append(0.0)
            continue

        if pred_result == gold_result:
            ratio = compute_time_ratio(db_file, pred_sql, gold_sql)
            time_ratios.append(ratio)
        else:
            time_ratios.append(0.0)

    ves = compute_ves(time_ratios)
    total = len(pred_sqls)

    print(f"\n{'='*50}")
    print(f"Results ({mode}):")
    print(f"  Accuracy (EX):   {ex_acc:.2%}")
    print(f"  Executable:      {executable_count/total:.2%} ({executable_count}/{total})")
    print(f"  VES:             {ves:.2f}")
    print(f"{'='*50}")

    return ex_acc


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--pred', type=str, required=True, help="Path to prediction JSON file")
    parser.add_argument('--gold', type=str, required=True, help="Path to gold SQL file (format: sql\\tdb_id)")
    parser.add_argument('--db_path', type=str, required=True, help="Path to database directory")
    parser.add_argument('--mode', type=str, default="greedy_search",
                       choices=["greedy_search", "major_voting", "pass@k"],
                       help="Evaluation mode")
    parser.add_argument('--num_workers', type=int, default=16, help="Number of parallel workers")

    opt = parser.parse_args()
    run_spider_eval(opt.gold, opt.pred, opt.db_path, opt.mode, opt.num_workers)


if __name__ == "__main__":
    main()
