"""
Multi-turn inference for text2sql with multi-GPU support.

Supports data parallel inference across multiple GPUs using Ray,
where each GPU runs an independent vLLM instance processing different questions.
"""

import argparse
import copy
import json
import os
import re
import sqlite3
import time
from typing import List, Dict, Optional, Tuple

import numpy as np
import pandas as pd
from tqdm import tqdm


class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (np.integer, np.floating)):
            return obj.item()
        return super().default(obj)


SQL_TIMEOUT = 5
OBS_MAX_ROWS = 50


def _parse_gpu_ids(value: Optional[str]) -> Optional[List[int]]:
    if not value:
        return None
    ids = []
    for part in value.split(","):
        part = part.strip()
        if not part:
            continue
        try:
            ids.append(int(part))
        except ValueError:
            return None
    return ids or None


def _get_gpu_memory_info():
    try:
        import torch
    except Exception:
        return None
    if not torch.cuda.is_available():
        return None
    mem_info = {}
    for idx in range(torch.cuda.device_count()):
        free, total = torch.cuda.mem_get_info(idx)
        mem_info[idx] = (free, total)
    return mem_info


def _filter_gpus_by_memory(
    gpu_ids: List[int],
    required_utilization: float,
    min_free_memory_gb: float,
    skip_check: bool,
) -> Tuple[List[int], List[Tuple[int, str]]]:
    if skip_check:
        return gpu_ids, []

    mem_info = _get_gpu_memory_info()
    if mem_info is None:
        return gpu_ids, []

    filtered = []
    skipped = []
    for gpu_id in gpu_ids:
        if gpu_id not in mem_info:
            skipped.append((gpu_id, "GPU ID not visible to torch"))
            continue
        free, total = mem_info[gpu_id]
        free_gb = free / (1024 ** 3)
        free_ratio = (free / total) if total else 0.0
        if min_free_memory_gb and free_gb < min_free_memory_gb:
            skipped.append((gpu_id, f"free {free_gb:.2f} GB < min_free_memory_gb {min_free_memory_gb:.2f} GB"))
            continue
        if free_ratio < required_utilization:
            skipped.append((gpu_id, f"free ratio {free_ratio:.3f} < gpu_memory_utilization {required_utilization:.2f}"))
            continue
        filtered.append(gpu_id)

    return filtered, skipped


def _sanitize_for_tokenizer(text: str) -> str:
    if not text:
        return text
    text = re.sub(r'(.)\1{20,}', lambda m: m.group(1) * 20 + '', text)
    text = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]', '', text)
    return text


def execute_sql_single(db_file: str, sql: str, timeout: int = SQL_TIMEOUT):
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
        result = cursor.fetchall()
        columns = [desc[0] for desc in cursor.description] if cursor.description else []
        conn.rollback()
        return result, columns, "success", None
    except sqlite3.OperationalError as e:
        if "interrupt" in str(e).lower():
            return None, None, "timeout", f"SQL execution exceeded {timeout} seconds."
        return None, None, "error", str(e)
    except Exception as e:
        return None, None, "error", str(e)
    finally:
        if conn:
            try:
                conn.rollback()
                conn.close()
            except:
                pass


def render_observation(result, columns, status, error, sql, turns_left) -> str:
    reminder = f"<reminder>You have {turns_left} turns left to complete the task.</reminder>"

    if status == "timeout":
        obs = f"STATUS: TIMEOUT\nERROR_TYPE: TIMEOUT\nMESSAGE: {error}\nSQL: {sql}"
        return f"\n\n<observation>\n{_sanitize_for_tokenizer(obs)}\n{reminder}\n</observation>\n\n"

    if status == "error":
        obs = f"STATUS: ERROR\nERROR_TYPE: EXECUTION_ERROR\nMESSAGE: {error}\nSQL: {sql}"
        return f"\n\n<observation>\n{_sanitize_for_tokenizer(obs)}\n{reminder}\n</observation>\n\n"

    row_count = len(result)
    col_str = ", ".join(columns) if columns else "N/A"

    if row_count == 0:
        obs = f"STATUS: OK\nROW_COUNT: 0\nCOLUMNS: {col_str}"
        return f"\n\n<observation>\n{_sanitize_for_tokenizer(obs)}\n{reminder}\n</observation>\n\n"

    df = pd.DataFrame(result, columns=columns if len(columns) > 0 else None)

    if row_count > OBS_MAX_ROWS:
        data_str = df.head(OBS_MAX_ROWS).to_string(index=False)
        obs = f"STATUS: OK\nROW_COUNT: {row_count}\nINFO: RESULT TRUNCATED TO {OBS_MAX_ROWS} ROWS\nCOLUMNS: {col_str}\nDATA:\n{data_str}"
    else:
        data_str = df.to_string(index=False)
        obs = f"STATUS: OK\nROW_COUNT: {row_count}\nCOLUMNS: {col_str}\nDATA:\n{data_str}"

    return f"\n\n<observation>\n{_sanitize_for_tokenizer(obs)}\n{reminder}\n</observation>\n\n"


def extract_sql_from_tag(response: str) -> Optional[str]:
    match = re.search(r"<sql>(.*?)</sql>", response, re.DOTALL)
    return match.group(1).strip() if match else None


def extract_final_sql(response: str) -> Optional[str]:
    match = re.search(r"<solution>(.*?)</solution>", response, re.DOTALL)
    return match.group(1).strip() if match else None


def get_db_file(db_path: str, db_id: str) -> str:
    """Get database file path with unified structure: {db_path}/{db_id}/{db_id}.sqlite"""
    return os.path.join(db_path, db_id, f"{db_id}.sqlite")


def run_multi_turn(llm, tokenizer, prompt: List[Dict], db_file: str, max_turns: int, sampling_params) -> tuple:
    """Single trajectory multi-turn inference."""
    chat_history = list(prompt)
    full_response = ""

    for turn in range(max_turns):
        text_prompt = tokenizer.apply_chat_template(chat_history, add_generation_prompt=True, tokenize=False)
        outputs = llm.generate([text_prompt], sampling_params, use_tqdm=False)
        response = outputs[0].outputs[0].text

        # Check for solution tag
        if "<solution>" in response:
            response = response + "</solution>" if "</solution>" not in response else response
            chat_history.append({"role": "assistant", "content": response})
            full_response += response
            break

        # Check for sql tag
        if "<sql>" in response:
            response = response + "</sql>" if "</sql>" not in response else response
            chat_history.append({"role": "assistant", "content": response})
            full_response += response

            sql = extract_sql_from_tag(response)
            turns_left = max_turns - turn - 1

            if sql is None:
                observation = f"\n\n<observation>\nSTATUS: ERROR\nERROR_TYPE: INVALID_ACTION\nMESSAGE: No valid SQL found in action.\n<reminder>You have {turns_left} turns left to complete the task.</reminder>\n</observation>\n\n"
            else:
                result, columns, status, error = execute_sql_single(db_file, sql)
                observation = render_observation(result, columns, status, error, sql, turns_left)

            chat_history.append({"role": "user", "content": observation})
            full_response += observation
        else:
            chat_history.append({"role": "assistant", "content": response})
            full_response += response

    return full_response, extract_final_sql(full_response)


def run_multi_turn_batch(
    llm, tokenizer, prompt: List[Dict], db_file: str, max_turns: int, sampling_params, n: int
) -> List[tuple]:
    """
    Parallel multi-turn inference for n trajectories.

    Uses batch processing at each turn to maximize vLLM throughput.
    Each trajectory maintains independent chat history and SQL execution.
    """
    if n == 1:
        return [run_multi_turn(llm, tokenizer, prompt, db_file, max_turns, sampling_params)]

    # Initialize n independent contexts (deep copy to ensure independence)
    contexts = [
        {
            "chat_history": copy.deepcopy(prompt),
            "full_response": "",
            "done": False,
        }
        for _ in range(n)
    ]

    for turn in range(max_turns):
        # Collect active (not done) contexts
        active_indices = [i for i, ctx in enumerate(contexts) if not ctx["done"]]
        if not active_indices:
            break

        # Batch generate for all active contexts
        text_prompts = [
            tokenizer.apply_chat_template(
                contexts[i]["chat_history"], add_generation_prompt=True, tokenize=False
            )
            for i in active_indices
        ]
        outputs = llm.generate(text_prompts, sampling_params, use_tqdm=False)

        # Process each output independently
        for idx, output in zip(active_indices, outputs):
            ctx = contexts[idx]
            response = output.outputs[0].text

            # Check for solution tag
            if "<solution>" in response:
                response = response + "</solution>" if "</solution>" not in response else response
                ctx["chat_history"].append({"role": "assistant", "content": response})
                ctx["full_response"] += response
                ctx["done"] = True
                continue

            # Check for sql tag
            if "<sql>" in response:
                response = response + "</sql>" if "</sql>" not in response else response
                ctx["chat_history"].append({"role": "assistant", "content": response})
                ctx["full_response"] += response

                sql = extract_sql_from_tag(response)
                turns_left = max_turns - turn - 1

                if sql is None:
                    observation = f"\n\n<observation>\nSTATUS: ERROR\nERROR_TYPE: INVALID_ACTION\nMESSAGE: No valid SQL found in action.\n<reminder>You have {turns_left} turns left to complete the task.</reminder>\n</observation>\n\n"
                else:
                    result, columns, status, error = execute_sql_single(db_file, sql)
                    observation = render_observation(result, columns, status, error, sql, turns_left)

                ctx["chat_history"].append({"role": "user", "content": observation})
                ctx["full_response"] += observation
            else:
                ctx["chat_history"].append({"role": "assistant", "content": response})
                ctx["full_response"] += response

    # Extract results
    results = []
    for ctx in contexts:
        full_response = ctx["full_response"]
        pred_sql = extract_final_sql(full_response)
        results.append((full_response, pred_sql))

    return results


def convert_numpy_types(obj):
    """Recursively convert numpy types to Python native types."""
    if isinstance(obj, np.ndarray):
        return [convert_numpy_types(item) for item in obj.tolist()]
    elif isinstance(obj, (np.integer,)):
        return int(obj)
    elif isinstance(obj, (np.floating,)):
        return float(obj)
    elif isinstance(obj, dict):
        return {k: convert_numpy_types(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [convert_numpy_types(item) for item in obj]
    return obj


def load_data(input_path: str) -> List[Dict]:
    if input_path.endswith(".parquet"):
        df = pd.read_parquet(input_path)
        data = df.to_dict(orient="records")
        return [convert_numpy_types(sample) for sample in data]
    else:
        with open(input_path, "r", encoding="utf-8") as f:
            return json.load(f)


def run_single_gpu(args):
    """Original single-GPU inference logic."""
    from vllm import LLM, SamplingParams

    data = load_data(args.input_path)
    print(f"Loaded {len(data)} samples")
    print(f"Generating {args.n} samples per question")

    llm = LLM(
        model=args.model_path,
        tensor_parallel_size=args.tensor_parallel_size,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        trust_remote_code=True,
        enforce_eager=True,
    )
    tokenizer = llm.get_tokenizer()
    sampling_params = SamplingParams(
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        max_tokens=args.max_tokens,
        stop=["</sql>", "</solution>"],
    )

    results = []
    skipped = 0
    for sample in tqdm(data, desc="Inferring"):
        db_id = sample["db_id"]
        prompt = sample["prompt"]
        db_file = get_db_file(args.db_path, db_id)

        try:
            batch_results = run_multi_turn_batch(
                llm, tokenizer, prompt, db_file, args.max_turns, sampling_params, args.n
            )
            responses = [r[0] for r in batch_results]
            pred_sqls = [r[1] for r in batch_results]
        except ValueError as e:
            err_msg = str(e).lower()
            if "too long" in err_msg or "exceed" in err_msg or "longer than" in err_msg:
                skipped += 1
                responses = [""] * args.n
                pred_sqls = [None] * args.n
            else:
                raise

        results.append({
            **sample,
            "responses": responses,
            "pred_sqls": pred_sqls
        })

    with open(args.output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False, cls=NumpyEncoder)
    print(f"Results saved to {args.output_path}")
    if skipped > 0:
        print(f"Skipped {skipped} samples due to prompt length exceeding max_model_len")


def run_multi_gpu(args):
    """Multi-GPU inference using Ray.

    Uses num_gpus=0 to avoid conflicts with vLLM's internal GPU management.
    GPU isolation is done via manual CUDA_VISIBLE_DEVICES setting.
    """
    import ray

    data = load_data(args.input_path)
    print(f"Loaded {len(data)} samples")
    print(f"Generating {args.n} samples per question")

    env_gpu_ids = _parse_gpu_ids(os.environ.get("CUDA_VISIBLE_DEVICES"))
    if args.gpu_ids:
        gpu_ids = _parse_gpu_ids(args.gpu_ids)
        if gpu_ids is None:
            raise ValueError("Invalid --gpu_ids format. Use a comma-separated list like '0,1,2'.")
    elif env_gpu_ids:
        gpu_ids = env_gpu_ids[:args.num_gpus]
    else:
        gpu_ids = list(range(args.num_gpus))

    if not gpu_ids:
        raise ValueError("No GPUs selected. Check --gpu_ids or CUDA_VISIBLE_DEVICES.")

    gpu_ids, skipped_gpus = _filter_gpus_by_memory(
        gpu_ids,
        args.gpu_memory_utilization,
        args.min_free_memory_gb,
        args.skip_gpu_memory_check,
    )

    for gpu_id, reason in skipped_gpus:
        print(f"Skipping GPU {gpu_id}: {reason}")

    if len(gpu_ids) < args.tp_per_instance:
        raise RuntimeError(
            "No usable GPUs meet the free-memory requirements. "
            "Free GPU memory or lower --gpu_memory_utilization."
        )

    num_instances = len(gpu_ids) // args.tp_per_instance
    if len(gpu_ids) % args.tp_per_instance != 0:
        print(
            f"Dropping {len(gpu_ids) % args.tp_per_instance} GPU(s) to satisfy tp_per_instance={args.tp_per_instance}."
        )
        gpu_ids = gpu_ids[: num_instances * args.tp_per_instance]

    print(f"Using {len(gpu_ids)} GPUs with {num_instances} vLLM instances (TP={args.tp_per_instance} each)")

    # Create GPU assignments
    device_ids_list = []
    for i in range(num_instances):
        start_gpu = i * args.tp_per_instance
        end_gpu = start_gpu + args.tp_per_instance
        device_ids = ",".join(str(g) for g in gpu_ids[start_gpu:end_gpu])
        device_ids_list.append(device_ids)

    # Shard data across instances (round-robin)
    data_shards = [[] for _ in range(num_instances)]
    index_shards = [[] for _ in range(num_instances)]
    for idx, sample in enumerate(data):
        shard_id = idx % num_instances
        data_shards[shard_id].append(sample)
        index_shards[shard_id].append(idx)

    for i, shard in enumerate(data_shards):
        print(f"  Worker {i} (CUDA_VISIBLE_DEVICES={device_ids_list[i]}): {len(shard)} samples")

    # Prepare arguments dict for workers
    args_dict = {
        "model_path": args.model_path,
        "db_path": args.db_path,
        "max_turns": args.max_turns,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "max_tokens": args.max_tokens,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "max_model_len": args.max_model_len,
        "n": args.n,
        "tp_per_instance": args.tp_per_instance,
    }

    # Define Ray remote function with num_gpus=0 to avoid conflicts with vLLM
    @ray.remote(num_gpus=0)
    def ray_worker_infer(
        worker_id: int,
        device_ids: str,
        data_shard: List[Dict],
        original_indices: List[int],
        args_dict: Dict,
    ) -> Tuple[List[Dict], int]:
        """Ray worker with manual GPU allocation."""
        if len(data_shard) == 0:
            print(f"[Worker {worker_id}] No data to process")
            return [], 0

        # CRITICAL: Set CUDA_VISIBLE_DEVICES BEFORE importing vLLM
        os.environ["CUDA_VISIBLE_DEVICES"] = device_ids

        # Import vLLM AFTER setting environment variable
        from vllm import LLM, SamplingParams

        print(f"[Worker {worker_id}] Starting, processing {len(data_shard)} samples")
        print(f"[Worker {worker_id}] CUDA_VISIBLE_DEVICES={device_ids}")

        tp_size = len(device_ids.split(","))
        llm = LLM(
            model=args_dict["model_path"],
            tensor_parallel_size=tp_size,
            gpu_memory_utilization=args_dict["gpu_memory_utilization"],
            max_model_len=args_dict["max_model_len"],
            trust_remote_code=True,
            enforce_eager=True,
        )
        tokenizer = llm.get_tokenizer()
        sampling_params = SamplingParams(
            temperature=args_dict["temperature"],
            top_p=args_dict["top_p"],
            top_k=args_dict["top_k"],
            max_tokens=args_dict["max_tokens"],
            stop=["</sql>", "</solution>"],
        )

        results = []
        skipped = 0

        for sample, orig_idx in tqdm(
            zip(data_shard, original_indices),
            total=len(data_shard),
            desc=f"Worker {worker_id}",
        ):
            db_id = sample["db_id"]
            prompt = sample["prompt"]
            db_file = get_db_file(args_dict["db_path"], db_id)

            try:
                batch_results = run_multi_turn_batch(
                    llm, tokenizer, prompt, db_file, args_dict["max_turns"], sampling_params, args_dict["n"]
                )
                responses = [r[0] for r in batch_results]
                pred_sqls = [r[1] for r in batch_results]
            except ValueError as e:
                err_msg = str(e).lower()
                if "too long" in err_msg or "exceed" in err_msg or "longer than" in err_msg:
                    skipped += 1
                    responses = [""] * args_dict["n"]
                    pred_sqls = [None] * args_dict["n"]
                else:
                    raise

            results.append({
                "_original_index": orig_idx,
                **sample,
                "responses": responses,
                "pred_sqls": pred_sqls,
            })

        print(f"[Worker {worker_id}] Completed. Skipped {skipped} samples.")
        return results, skipped

    # CRITICAL: Prevent Ray from overriding CUDA_VISIBLE_DEVICES in workers
    os.environ["RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO"] = "0"

    # Initialize Ray
    ray.init(ignore_reinit_error=True)

    try:
        # Submit all tasks
        print(f"Launching {num_instances} Ray workers...")
        futures = []
        for i in range(num_instances):
            future = ray_worker_infer.remote(
                i,
                device_ids_list[i],
                data_shards[i],
                index_shards[i],
                args_dict,
            )
            futures.append(future)

        # Wait for all results
        print("Waiting for all workers to complete...")
        worker_outputs = ray.get(futures)

        # Collect and merge results
        print("Collecting results from workers...")
        all_results = []
        total_skipped = 0

        for results, skipped in worker_outputs:
            all_results.extend(results)
            total_skipped += skipped

        # Sort by original index to restore order
        all_results.sort(key=lambda x: x["_original_index"])

        # Remove the temporary index field
        for result in all_results:
            del result["_original_index"]

        # Save final results
        with open(args.output_path, "w", encoding="utf-8") as f:
            json.dump(all_results, f, indent=2, ensure_ascii=False, cls=NumpyEncoder)

        print(f"Results saved to {args.output_path}")
        if total_skipped > 0:
            print(f"Skipped {total_skipped} samples due to prompt length exceeding max_model_len")

    finally:
        ray.shutdown()


def main():
    parser = argparse.ArgumentParser(description="Multi-turn text2sql inference with multi-GPU support")
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--input_path", type=str, required=True)
    parser.add_argument("--output_path", type=str, required=True)
    parser.add_argument("--db_path", type=str, required=True)
    parser.add_argument("--max_turns", type=int, default=6)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top_p", type=float, default=0.95)
    parser.add_argument("--top_k", type=int, default=-1)
    parser.add_argument("--max_tokens", type=int, default=3000)
    parser.add_argument("--tensor_parallel_size", type=int, default=1,
                       help="Tensor parallel size (only used in single-GPU mode)")
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.95)
    parser.add_argument("--max_model_len", type=int, default=None)
    parser.add_argument("--n", type=int, default=1, help="Number of samples to generate per question")

    # Multi-GPU arguments
    parser.add_argument("--num_gpus", type=int, default=1,
                       help="Total number of GPUs to use. If > 1, enables multi-GPU mode.")
    parser.add_argument("--gpu_ids", type=str, default=None,
                       help="Comma-separated list of GPU IDs to use (overrides --num_gpus and CUDA_VISIBLE_DEVICES).")
    parser.add_argument("--tp_per_instance", type=int, default=1,
                       help="Tensor parallel size per vLLM instance (for large models)")
    parser.add_argument("--min_free_memory_gb", type=float, default=0.0,
                       help="Skip GPUs with less than this free memory at startup.")
    parser.add_argument("--skip_gpu_memory_check", action="store_true",
                       help="Skip preflight GPU free-memory checks.")

    args = parser.parse_args()

    # Validate arguments
    requested_gpu_ids = _parse_gpu_ids(args.gpu_ids)
    requested_gpu_count = len(requested_gpu_ids) if requested_gpu_ids else args.num_gpus
    if requested_gpu_count > 1:
        if requested_gpu_count % args.tp_per_instance != 0:
            raise ValueError(
                f"num_gpus ({requested_gpu_count}) must be divisible by tp_per_instance ({args.tp_per_instance})"
            )
        run_multi_gpu(args)
    else:
        run_single_gpu(args)


if __name__ == "__main__":
    main()
