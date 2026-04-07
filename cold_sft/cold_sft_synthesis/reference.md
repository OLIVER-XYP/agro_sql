0. 数据长什么样 & 目标回顾

你现在一条原始样本大致是这样（JSONL / JSON）：

{
  "db_id": "movie_platform",
  "prompt": "...(超长 schema + 任务说明 + 示例 + Question)...",
  "sql": "SELECT movie_title, movie_release_year, director_name FROM movies ORDER BY movie_popularity DESC LIMIT 1 "
}


prompt：已经是你给 teacher 的“完整指令+schema+question+few-shot example”，非常好，可以直接作为base prompt。

sql：gold SQL，用来做 EX 检查（执行结果对比）。

目标：

对每条样本 (db_id, prompt, gold_sql)，我们要用 teacher 合成 多轮 <think><sql><observation><think>...<solution> trajectory；

每个 (question, sample_id) 一条 episode，最多 6 turns，一条 episode 成功就保存；

在多协程环境下跑这个采样；

最终把 trajectory 保存到文件里，给 SFT 冷启动用。

1. 总体架构概览

可以想象成 3 层：

数据读取层

负责从 JSON/JSONL 读出原始样本，构造“任务队列”；

调度 + 多协程 worker 层

一个调度器 + N 个 worker 协程：

每个 worker 反复从队列中拿 (example_id, sample_id)，跑 run_episode()，得到 trajectory 或 None；

合成 & 保存层

run_episode() 里封装：prompt 构造 → 调 teacher → parse → 执行 SQL → 更新 history；

成功的 episode 调 save_trajectory() 写入文件。

下面按顺序细化。

2. 数据读取 & 任务队列构造
2.1 读数据

伪代码：

import json

def load_examples(path):
    examples = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            ex = json.loads(line)
            examples.append({
                "id": len(examples),
                "db_id": ex["db_id"],
                "base_prompt": ex["prompt"],
                "gold_sql": ex["sql"],
            })
    return examples

2.2 构造任务队列

假设每条样本要采 NUM_SAMPLES_PER_Q=20 条 trajectory：

from dataclasses import dataclass

@dataclass
class Task:
    example_id: int
    sample_id: int  # 0~19

def build_task_queue(examples, samples_per_question=20):
    tasks = []
    for ex in examples:
        for k in range(samples_per_question):
            tasks.append(Task(example_id=ex["id"], sample_id=k))
    return tasks


然后放到 asyncio.Queue 里：

import asyncio

task_queue = asyncio.Queue()
for t in tasks:
    task_queue.put_nowait(t)

3. 多协程 worker & 调度逻辑
3.1 worker 结构

每个 worker 协程做的事很简单：

从 task_queue 里 get() 一个任务（阻塞直到有任务或者 queue 空）；

根据 example_id 找到对应样本；

调 run_episode() 合成一条 trajectory；

如果成功，就调用 save_trajectory()；

把 task_queue.task_done()，回到步骤 1。

伪代码：

async def worker(worker_id, task_queue, examples, db_pool, teacher_client, writer):
    while True:
        try:
            task = await task_queue.get()
        except asyncio.CancelledError:
            break

        ex = examples[task.example_id]
        try:
            traj = await run_episode_async(
                ex=ex,
                db_pool=db_pool,
                teacher_client=teacher_client,
            )
            if traj is not None:
                await writer.write_trajectory(ex, task, traj)
        except Exception as e:
            # log 一下，不要让一个异常干翻整个 worker
            print(f"[worker {worker_id}] episode error: {e!r}")

        task_queue.task_done()

3.2 调度器启动 &关闭
async def main():
    examples = load_examples("data.jsonl")
    tasks = build_task_queue(examples, samples_per_question=20)

    task_queue = asyncio.Queue()
    for t in tasks:
        task_queue.put_nowait(t)

    db_pool = init_db_pool()              # 按 db_id 建连接池 / 连接 map
    teacher_client = init_teacher_client()# 封装 LLM 调用

    writer = TrajectoryWriter("output_trajectories.jsonl")

    num_workers = 32
    workers = [
        asyncio.create_task(
            worker(i, task_queue, examples, db_pool, teacher_client, writer)
        )
        for i in range(num_workers)
    ]

    await task_queue.join()   # 等所有任务完成

    # 结束所有 worker
    for w in workers:
        w.cancel()
    await asyncio.gather(*workers, return_exceptions=True)

    await writer.close()

4. 单个 episode 逻辑：history + MAX_STEP_RETRY

核心原则：

每个 episode 有自己的 history；

每个 step 最多 MAX_STEP_RETRY 次重试；

某一步超过重试次数 → 整条 episode 返回 None（废弃）；

4.1 run_episode: 主循环（max turns = 6）
MAX_TURNS = 6
MAX_STEP_RETRY = 2

async def run_episode_async(ex, db_pool, teacher_client):
    """
    ex: {"id", "db_id", "base_prompt", "gold_sql"}
    返回: 如果成功 -> trajectory (list[step])；失败 -> None
    """
    history = []  # 每个元素: {"think", "sql", "observation", "solution", "is_final"}

    for turn in range(1, MAX_TURNS + 1):
        # 每一步内部有 retry 机制
        step_ok = False
        for attempt in range(MAX_STEP_RETRY):
            prompt = build_prompt(ex["base_prompt"], history, turn)
            resp_text = await teacher_client.generate(
                prompt,
                temperature=0.6,
                top_p=0.95,
                max_tokens=2048,
            )

            parsed = parse_step(resp_text)
            if not parsed["ok"]:
                # 解析失败，准备下一次 retry（同一步）
                # 下一次可以用 "你刚才格式错了，请只输出 ..." 一类 prompt
                continue

            step_ok = True
            is_final = parsed["is_final"]
            think = parsed["think"]
            sql = parsed["sql"]
            solution_sql = parsed["solution_sql"]

            if is_final:
                # 最后一轮, 不再执行 SQL
                history.append({
                    "turn": turn,
                    "think": think,
                    "sql": None,
                    "observation": None,
                    "solution": solution_sql,
                    "is_final": True,
                })
            else:
                # 中间轮: 执行 sql
                obs, success = await execute_sql_async(
                    db_pool, ex["db_id"], sql
                )
                if not success:
                    # SQL 执行失败, 整条 episode 作废
                    return None

                obs_text = render_observation(obs, success=True)
                history.append({
                    "turn": turn,
                    "think": think,
                    "sql": sql,
                    "observation": obs_text,
                    "solution": None,
                    "is_final": False,
                })

            break  # 跳出 retry loop

        if not step_ok:
            # 这一轮尝试了 MAX_STEP_RETRY 次都没成功, 丢弃整条
            return None

        if history[-1]["is_final"]:
            break

    # 如果走到这里还没有 final step, episode 失败
    if not history or not history[-1]["is_final"]:
        return None

    # EX 检查：final sql vs gold sql
    final_sql = history[-1]["solution"]
    ok = await check_sql_equivalence_async(
        db_pool, ex["db_id"], final_sql, ex["gold_sql"]
    )
    if not ok:
        return None

    return history

5. prompt 构造 & 解析输出
5.1 build_prompt：base_prompt + history

你的 base_prompt 已经含有所有说明、schema、example，这很好。我们只需要在后面加上当前 history：

def render_history(history):
    # 把之前每一轮的 <think>/<sql>/<observation> 都拼上去
    blocks = []
    for step in history:
        blocks.append(f"<think>{step['think']}</think>")
        if step["sql"] is not None:
            blocks.append(f"<sql>{step['sql']}</sql>")
        if step["observation"] is not None:
            blocks.append(step["observation"])  # observation 本来就带 tag
    return "\n".join(blocks)

def build_prompt(base_prompt, history, turn):
    hist_text = render_history(history)
    turn_hint = f"\n[Turn {turn}/{MAX_TURNS}] 请继续按照指定格式进行推理与查询。\n"

    # 如果需要，可以在 retry 时替换为更严厉/更具体的格式提示
    return base_prompt + "\n\n" + hist_text + turn_hint


⚠️ 注意：
base_prompt 里千万不要把 gold_sql 露出来，现在你的 data example 是分字段的，这点是安全的。

5.2 parse_step：从 teacher 输出里抓 <think><sql>/<solution>

简单版本（已经带一点“可修复”逻辑）：

import re

THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)
SQL_RE = re.compile(r"<sql>(.*?)</sql>", re.DOTALL | re.IGNORECASE)
SOL_RE = re.compile(r"<solution>(.*?)</solution>", re.DOTALL | re.IGNORECASE)

def parse_step(text: str):
    text = text.strip()
    lowered = text.lower()

    think = None
    sql = None
    solution_sql = None

    think_match = THINK_RE.search(text)
    if think_match:
        think = think_match.group(1).strip()

    sol_match = SOL_RE.search(text)
    if sol_match:
        solution_sql = sol_match.group(1).strip()

    sql_match = SQL_RE.search(text)
    if sql_match:
        sql = sql_match.group(1).strip()

    # final step 优先级
    if solution_sql is not None:
        if think is None:
            return {"ok": False}
        return {
            "ok": True,
            "is_final": True,
            "think": think,
            "sql": None,
            "solution_sql": solution_sql,
        }

    # 中间 step
    if sql is not None:
        if think is None:
            return {"ok": False}
        return {
            "ok": True,
            "is_final": False,
            "think": think,
            "sql": sql,
            "solution_sql": None,
        }

    # 尝试轻微修复: e.g. <think>...</think> + 裸 SELECT
    if "<think>" in lowered and "</think>" in lowered and "select" in lowered:
        if think is None:
            # 再试一次提取 think
            tm = THINK_RE.search(text)
            think = tm.group(1).strip() if tm else None
        sql_start = lowered.find("select")
        sql = text[sql_start:].strip()
        if think is not None:
            return {
                "ok": True,
                "is_final": False,
                "think": think,
                "sql": sql,
                "solution_sql": None,
            }

    # 实在不行就失败
    return {"ok": False}

6. 轨迹保存格式 & SFT 前处理
6.1 先存“原始 trajectory”，
推荐先把 episode 原样存下来，结构类似：

{
  "db_id": "movie_platform",
  "example_id": 0,
  "sample_id": 7,
  "base_prompt": "...原始 prompt...",
  "gold_sql": "SELECT ...",
  "turns": [
    {
      "turn": 1,
      "think": "I want to find the most popular movie ...",
      "sql": "SELECT ... FROM movies ORDER BY ... LIMIT 5",
      "observation": "<observation>...</observation>",
      "is_final": false
    },
    {
      "turn": 2,
      "think": "Now I can use the movie_popularity ...",
      "solution": "SELECT movie_title, movie_release_year, director_name FROM movies ORDER BY movie_popularity DESC LIMIT 1",
      "observation": null,
      "is_final": true
    }
  ]
}


TrajectoryWriter 可以就是不断往 jsonl 里 append：

class TrajectoryWriter:
    def __init__(self, path):
        self.f = open(path, "w", encoding="utf-8")
        self.lock = asyncio.Lock()  # 多协程写文件要加锁

    async def write_trajectory(self, ex, task, history):
        record = {
            "db_id": ex["db_id"],
            "example_id": ex["id"],
            "sample_id": task.sample_id,
            "base_prompt": ex["base_prompt"],
            "gold_sql": ex["gold_sql"],
            "turns": history,
        }
        line = json.dumps(record, ensure_ascii=False)
        async with self.lock:
            self.f.write(line + "\n")
            self.f.flush()

    async def close(self):
        self.f.close()



1. TeacherClient 设计思路

目标：

封装掉「调哪个模型、messages 结构、重试/backoff、timeout、QPS 限制」

对外暴露一个简单接口：

text = await teacher_client.generate(prompt, temperature=0.6, top_p=0.95, max_tokens=2048)


核心原则：

只创建一个底层 HTTP client / LLM client 实例，全局复用

用 semaphore 限制并发调用数，防止打爆 QPS / 连接池

做 429/5xx 的重试 + 指数退避

下面用 openai 官方 async client 举例（你可以换成别的 SDK/HTTP 客户端，思路一样）：

1.1 一个典型的 TeacherClient 封装
import asyncio
import random
import math
from openai import AsyncOpenAI
from openai import APIStatusError, RateLimitError, APITimeoutError

class TeacherClient:
    def __init__(
        self,
        model: str,
        api_key: str,
        max_concurrent: int = 16,
        max_retries: int = 5,
        timeout_s: float = 60.0,
    ):
        # 底层 HTTP client：只建一次
        self._client = AsyncOpenAI(api_key=api_key)
        self._model = model
        self._sem = asyncio.Semaphore(max_concurrent)
        self._max_retries = max_retries
        self._timeout_s = timeout_s

    async def generate(self, prompt: str, temperature: float, top_p: float, max_tokens: int) -> str:
        """
        prompt: 你已经拼好的大 prompt（包括 schema, 示例, history 等）
        返回: 纯文本 output（不拆 tag，这部分你在外面 parse）
        """
        async with self._sem:  # 控制并发
            for attempt in range(self._max_retries):
                try:
                    # 加 timeout，避免某次调用挂死
                    resp = await asyncio.wait_for(
                        self._client.chat.completions.create(
                            model=self._model,
                            messages=[
                                {"role": "user", "content": prompt},
                            ],
                            temperature=temperature,
                            top_p=top_p,
                            max_tokens=max_tokens,
                        ),
                        timeout=self._timeout_s,
                    )
                    return resp.choices[0].message.content

                except RateLimitError as e:
                    # QPS 被限，指数退避
                    wait = self._backoff(attempt)
                    print(f"[Teacher] RateLimit, retry in {wait:.2f}s (attempt {attempt+1})")
                    await asyncio.sleep(wait)
                    continue

                except APIStatusError as e:
                    # 5xx 可重试，4xx 通常不重试
                    if 500 <= e.status_code < 600:
                        wait = self._backoff(attempt)
                        print(f"[Teacher] 5xx error, retry in {wait:.2f}s (attempt {attempt+1})")
                        await asyncio.sleep(wait)
                        continue
                    # 非可恢复错误（比如 4xx 参数错误），直接抛出
                    raise

                except (APITimeoutError, asyncio.TimeoutError) as e:
                    wait = self._backoff(attempt)
                    print(f"[Teacher] Timeout, retry in {wait:.2f}s (attempt {attempt+1})")
                    await asyncio.sleep(wait)
                    continue

            # 所有重试都失败，抛异常给上层 episode，让 episode 返回 None
            raise RuntimeError("Teacher call failed after max retries")

    @staticmethod
    def _backoff(attempt: int, base: float = 1.0, cap: float = 10.0) -> float:
        # 指数退避 + 一点随机扰动
        exp = min(cap, base * (2 ** attempt))
        return exp * (0.5 + random.random() * 0.5)


要点：

AsyncOpenAI 在 __init__ 里只创建一次；

Semaphore 控制同时在飞的请求数量，比如 16 / 32；

每次调用 generate 内部自己做重试，不污染外面的 episode 逻辑。

如果你不用 openai SDK，而是 httpx.AsyncClient / aiohttp.ClientSession，只要保证「client 实例是全局共享的」，其余逻辑一模一样。

2. 多协程如何用这个 TeacherClient

很简单：在 main() 里创建一个 TeacherClient 实例，把它传给所有 worker：

async def main():
    examples = load_examples(...)
    tasks = build_task_queue(examples, samples_per_question=20)

    task_queue = asyncio.Queue()
    for t in tasks:
        task_queue.put_nowait(t)

    db_pool = init_db_pool(...)  # 或者 {db_id: conn}

    teacher_client = TeacherClient(
        model="gpt-4o",     # 举例
        api_key="YOUR_KEY",
        max_concurrent=16,  # 根据你的 QPS & 机器带宽来调
    )

    writer = TrajectoryWriter("traj.jsonl")

    num_workers = 32
    workers = [
        asyncio.create_task(
            worker(i, task_queue, examples, db_pool, teacher_client, writer)
        )
        for i in range(num_workers)
    ]

    await task_queue.join()
    for w in workers:
        w.cancel()
    await asyncio.gather(*workers, return_exceptions=True)
    await writer.close()


在 worker / episode 里就直接：

async def run_episode_async(ex, db_pool, teacher_client):
    history = []
    for turn in range(1, MAX_TURNS + 1):
        step_ok = False
        for attempt in range(MAX_STEP_RETRY):
            prompt = build_prompt(ex["base_prompt"], history, turn, attempt)
            try:
                resp_text = await teacher_client.generate(
                    prompt,
                    temperature=0.6,
                    top_p=0.95,
                    max_tokens=2048,
                )
            except Exception as e:
                # 调用级别的致命错误（比如多次重试都失败）
                return None

            parsed = parse_step(resp_text)
            if not parsed["ok"]:
                # 本 step 内 retry
                continue

            # ... 下面跟之前说的一样: execute_sql, 更新 history ...
            step_ok = True
            break

        if not step_ok:
            return None
    ...


关键点：

所有 worker 调的是同一个 teacher_client.generate；

teacherClient 内部的 semaphore 保证了“最多有 max_concurrent 个请求在路上”；

你可以有 32 个 worker，但如果 max_concurrent=16，最多只有 16 个 teacher 请求并行，其余 await queue，避免过载。