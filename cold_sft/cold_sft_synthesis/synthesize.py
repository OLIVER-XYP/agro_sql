import json
import asyncio
import argparse
import logging
from dataclasses import dataclass
from tqdm.asyncio import tqdm

from model import TeacherClient
from episode import run_episode, ConnectionPoolManager


@dataclass
class Task:
    example_id: int
    sample_id: int


def load_examples(path: str) -> list:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return [{"id": i, **ex} for i, ex in enumerate(data)]


def load_completed_tasks(output_path: str) -> set:
    """Load completed (example_id, sample_id) pairs from existing output file."""
    import os
    if not os.path.exists(output_path):
        return set()

    completed = set()
    try:
        with open(output_path, "r", encoding="utf-8") as f:
            for line in f:
                record = json.loads(line)
                completed.add((record["example_id"], record["sample_id"]))
    except Exception as e:
        print(f"Warning: Failed to load completed tasks: {e}")
        return set()

    return completed


class TrajectoryWriter:
    def __init__(self, path: str, append: bool = True):
        mode = "a" if append else "w"
        self.f = open(path, mode, encoding="utf-8")
        self.lock = asyncio.Lock()
        self.count = 0

    async def write(self, ex: dict, task: Task, history: list):
        record = {
            "db_id": ex["db_id"],
            "example_id": ex["id"],
            "sample_id": task.sample_id,
            "base_prompt": ex["prompt"],
            "gold_sql": ex["sql"],
            "turns": history,
        }
        async with self.lock:
            self.f.write(json.dumps(record, ensure_ascii=False) + "\n")
            self.f.flush()
            self.count += 1

    def close(self):
        self.f.close()


async def worker(
    worker_id: int,
    queue: asyncio.Queue,
    examples_dict: dict,
    teacher: TeacherClient,
    db_path: str,
    writer: TrajectoryWriter,
    pbar: tqdm,
    max_turns: int,
    pool_manager: ConnectionPoolManager,
):
    while True:
        try:
            task = queue.get_nowait()
        except asyncio.QueueEmpty:
            break

        ex = examples_dict[task.example_id]
        try:
            history = await run_episode(ex, teacher, db_path, max_turns, pool_manager)
            if history:
                await writer.write(ex, task, history)
        except Exception as e:
            print(f"[Worker {worker_id}] Error: {e!r}")

        pbar.update(1)
        queue.task_done()


async def main(args):
    import random

    examples = load_examples(args.input)
    print(f"Loaded {len(examples)} examples")

    # Random sampling if num_examples specified
    if args.num_examples and args.num_examples < len(examples):
        random.seed(args.random_seed)
        examples = random.sample(examples, args.num_examples)
        print(f"Randomly sampled {len(examples)} examples (seed={args.random_seed})")

        # Save selected example IDs for RL training exclusion
        selected_ids = [ex["id"] for ex in examples]
        sft_ids_file = args.output.replace(".jsonl", "_example_ids.json")
        with open(sft_ids_file, "w") as f:
            json.dump(selected_ids, f)
        print(f"Saved selected example IDs to {sft_ids_file}")

    # Create examples dict for fast lookup by ID
    examples_dict = {ex["id"]: ex for ex in examples}

    # Load completed tasks for resume (unless --no-resume is specified)
    completed = set()
    if not args.no_resume:
        completed = load_completed_tasks(args.output)
        if completed:
            print(f"Found {len(completed)} completed tasks, resuming...")

    queue = asyncio.Queue()
    skipped = 0
    for ex in examples:
        for s in range(args.samples_per_question):
            task = Task(example_id=ex["id"], sample_id=s)
            if (task.example_id, task.sample_id) in completed:
                skipped += 1
                continue
            queue.put_nowait(task)

    total_tasks = queue.qsize()
    if skipped > 0:
        print(f"Total tasks: {total_tasks} (skipped {skipped} completed)")
    else:
        print(f"Total tasks: {total_tasks}")

    teacher = TeacherClient(
        api_base=args.api_base,
        api_key=args.api_key,
        model=args.model,
        max_concurrent=args.num_workers,
    )

    pool_manager = ConnectionPoolManager()
    writer = TrajectoryWriter(args.output, append=not args.no_resume)
    pbar = tqdm(total=total_tasks, desc="Synthesizing")

    workers = [
        asyncio.create_task(
            worker(i, queue, examples_dict, teacher, args.db_path, writer, pbar, args.max_turns, pool_manager)
        )
        for i in range(args.num_workers)
    ]

    await asyncio.gather(*workers)
    pbar.close()
    writer.close()
    pool_manager.close_all()

    print(f"Done. Saved {writer.count} trajectories to {args.output}")


async def test(args):
    """Test: load one example, synthesize 20 trajectories."""
    examples = load_examples(args.input)
    ex = examples[args.example_id]
    print(f"Testing example {args.example_id}: db_id={ex['db_id']}")

    teacher = TeacherClient(
        api_base=args.api_base,
        api_key=args.api_key,
        model=args.model,
        max_concurrent=20,
    )

    results = []
    for i in range(20):
        print(f"  Sample {i+1}/20...", end=" ", flush=True)
        history = await run_episode(ex, teacher, args.db_path, args.max_turns)
        if history:
            results.append({
                "db_id": ex["db_id"],
                "example_id": ex["id"],
                "sample_id": i,
                "base_prompt": ex["prompt"],
                "gold_sql": ex["sql"],
                "turns": history,
            })
            print(f"OK ({len(history)} turns)")
        else:
            print("FAILED")

    with open(args.output, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"Done. Saved {len(results)}/20 trajectories to {args.output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Synthesize multi-turn Text2SQL trajectories")
    parser.add_argument("--test", action="store_true", help="Test mode: one example, 5 samples")
    parser.add_argument("--example-id", type=int, default=0, help="Example ID for test mode")
    parser.add_argument("--input", default="bird_sft_train.json", help="Input JSON file")
    parser.add_argument("--output", default="trajectories.jsonl", help="Output JSONL file")
    parser.add_argument("--db-path", default="bird/train_databases", help="Database directory")
    parser.add_argument("--api-base", required=True, help="OpenAI-compatible API base URL")
    parser.add_argument("--api-key", default="EMPTY", help="API key")
    parser.add_argument("--model", required=True, help="Model name")
    parser.add_argument("--samples-per-question", type=int, default=20, help="Samples per question")
    parser.add_argument("--num-workers", type=int, default=32, help="Number of workers")
    parser.add_argument("--max-turns", type=int, default=6, help="Max turns per episode")
    parser.add_argument("--num-examples", type=int, help="Number of examples to randomly sample (default: all)")
    parser.add_argument("--random-seed", type=int, default=42, help="Random seed for sampling")
    parser.add_argument("--no-resume", action="store_true", help="Start fresh, ignore existing output file")

    parser.add_argument("--verbose", "-v", action="store_true", help="Enable verbose logging")

    args = parser.parse_args()

    # Setup logging
    level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    if args.test:
        asyncio.run(test(args))
    else:
        asyncio.run(main(args))
