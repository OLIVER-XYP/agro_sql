import re
import logging
import sqlite3
import queue
from execution import execute_sql

logger = logging.getLogger(__name__)

MAX_STEP_RETRY = 3
SQL_TIMEOUT = 10
OBS_MAX_ROWS = 50


class ConnectionPool:
    """Simple connection pool for SQLite."""
    def __init__(self, db_path: str, pool_size: int = 4):
        self.db_path = db_path
        self.pool = queue.Queue(maxsize=pool_size)
        for _ in range(pool_size):
            conn = sqlite3.connect(db_path, check_same_thread=False, timeout=30)
            self.pool.put(conn)

    def get(self):
        return self.pool.get()

    def put(self, conn):
        self.pool.put(conn)

    def close_all(self):
        while not self.pool.empty():
            try:
                conn = self.pool.get_nowait()
                conn.close()
            except queue.Empty:
                break


class ConnectionPoolManager:
    """Manages connection pools for multiple databases."""
    def __init__(self):
        self.pools = {}

    def get_pool(self, db_path: str) -> ConnectionPool:
        if db_path not in self.pools:
            self.pools[db_path] = ConnectionPool(db_path)
        return self.pools[db_path]

    def close_all(self):
        for pool in self.pools.values():
            pool.close_all()

THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)
SQL_RE = re.compile(r"<sql>(.*?)</sql>", re.DOTALL | re.IGNORECASE)
SOL_RE = re.compile(r"<solution>(.*?)</solution>", re.DOTALL | re.IGNORECASE)


def truncate_after_first_action(text: str) -> str:
    """Truncate text after first </sql> or </solution>, discard trailing content."""
    lowered = text.lower()
    sql_end = lowered.find("</sql>")
    sol_end = lowered.find("</solution>")

    # Find the first ending tag
    if sql_end != -1 and (sol_end == -1 or sql_end < sol_end):
        return text[:sql_end + 6]  # len("</sql>") = 6
    elif sol_end != -1:
        return text[:sol_end + 11]  # len("</solution>") = 11
    return text


def parse_step(text: str) -> dict:
    """Parse model output to extract <think>, <sql>, <solution> with repair logic."""
    # Truncate after first </sql> or </solution> to discard trailing content
    text = truncate_after_first_action(text.strip())
    lowered = text.lower()

    think_match = THINK_RE.search(text)
    sql_match = SQL_RE.search(text)
    sol_match = SOL_RE.search(text)

    think = think_match.group(1).strip() if think_match else None
    sql = sql_match.group(1).strip() if sql_match else None
    solution = sol_match.group(1).strip() if sol_match else None

    # Final step: <solution> takes priority
    if solution and think:
        return {"ok": True, "is_final": True, "think": think, "sql": None, "solution": solution}

    # Intermediate step: <sql>
    if sql and think:
        return {"ok": True, "is_final": False, "think": think, "sql": sql, "solution": None}

    # Repair 1: <sql> without <think> - treat content before <sql> as think
    if sql and not think:
        sql_start = lowered.find("<sql>")
        before_sql = text[:sql_start].strip() if sql_start > 0 else ""
        if before_sql:
            # Clean up any stray tags
            before_sql = re.sub(r"</?think>|</?solution>|</?sql>", "", before_sql, flags=re.IGNORECASE).strip()
            if before_sql:
                return {"ok": True, "is_final": False, "think": before_sql, "sql": sql, "solution": None}

    # Repair 2: <solution> without <think> - treat content before <solution> as think
    if solution and not think:
        sol_start = lowered.find("<solution>")
        before_sol = text[:sol_start].strip() if sol_start > 0 else ""
        if before_sol:
            # Clean up any stray tags
            before_sol = re.sub(r"</?think>|</?solution>|</?sql>", "", before_sol, flags=re.IGNORECASE).strip()
            if before_sol:
                return {"ok": True, "is_final": True, "think": before_sol, "sql": None, "solution": solution}

    # Repair 3: <think>...</think> followed by bare SELECT (no <sql> tags)
    if think and not sql and not solution and "select" in lowered:
        think_end = lowered.find("</think>")
        if think_end != -1:
            after_think = text[think_end + 8:].strip()
            if after_think.lower().startswith("select"):
                return {"ok": True, "is_final": False, "think": think, "sql": after_think, "solution": None}

    return {"ok": False}


def render_history(history: list) -> str:
    """Render history as text for prompt continuation."""
    blocks = []
    for step in history:
        blocks.append(f"<think>{step['think']}</think>")
        if step.get("sql"):
            blocks.append(f"<sql>{step['sql']}</sql>")
        if step.get("observation"):
            blocks.append(step["observation"])
        if step.get("solution"):
            blocks.append(f"<solution>{step['solution']}</solution>")
    return "\n".join(blocks)


def render_observation(result, columns, error: str = None, sql: str = None, turns_left: int = 0) -> str:
    """Render SQL result as structured <observation> block."""
    import pandas as pd

    reminder_text = f"<reminder>You have {turns_left} turns left to complete the task.</reminder>"

    # Error cases
    if error:
        if "timeout" in error.lower():
            obs = f"STATUS: TIMEOUT\nERROR_TYPE: SQL_TIMEOUT\nMESSAGE: Query execution exceeded {SQL_TIMEOUT} seconds\nSQL:\n{sql if sql else 'N/A'}"
        else:
            obs = f"STATUS: ERROR\nERROR_TYPE: EXECUTION_ERROR\nMESSAGE: {error}\nSQL:\n{sql if sql else 'N/A'}"
        return f"\n\n<observation>\n{obs}\n{reminder_text}\n</observation>\n\n"

    # Empty result
    if not result:
        col_str = ", ".join(columns) if columns else "N/A"
        obs = f"STATUS: OK\nROW_COUNT: 0\nCOLUMNS: {col_str}"
        return f"\n\n<observation>\n{obs}\n{reminder_text}\n</observation>\n\n"

    # Normal result
    row_count = len(result)
    col_str = ", ".join(columns) if columns else "N/A"

    # Format data as table
    df = pd.DataFrame(result, columns=columns if columns else None)

    # Check if truncation needed
    if row_count > OBS_MAX_ROWS:
        df = df.head(OBS_MAX_ROWS)
        data_str = df.to_string(index=False)
        obs = f"STATUS: OK\nROW_COUNT: {row_count}\nINFO: RESULT TRUNCATED TO {OBS_MAX_ROWS} ROWS\nCOLUMNS: {col_str}\nDATA:\n{data_str}"
    else:
        data_str = df.to_string(index=False)
        obs = f"STATUS: OK\nROW_COUNT: {row_count}\nCOLUMNS: {col_str}\nDATA:\n{data_str}"

    return f"\n\n<observation>\n{obs}\n{reminder_text}\n</observation>\n\n"


def execute_sql_safe(db_path: str, sql: str, pool_manager: ConnectionPoolManager = None) -> tuple:
    """Execute SQL with timeout, return (result, columns, error)."""
    import threading

    result_container = {"result": None, "columns": None, "error": None}

    def run_query():
        conn = None
        pool = None
        try:
            if pool_manager:
                pool = pool_manager.get_pool(db_path)
                conn = pool.get()
            else:
                conn = sqlite3.connect(db_path)

            cursor = conn.cursor()
            conn.execute("BEGIN TRANSACTION;")
            cursor.execute(sql)
            result_container["result"] = cursor.fetchall()
            result_container["columns"] = [desc[0] for desc in cursor.description] if cursor.description else []
            conn.rollback()
        except Exception as e:
            if conn:
                try:
                    conn.rollback()
                except:
                    pass
            result_container["error"] = f"Error executing SQL: {str(e)}, db file: {db_path}"
        finally:
            if pool and conn:
                pool.put(conn)
            elif conn and not pool_manager:
                conn.close()

    thread = threading.Thread(target=run_query)
    thread.start()
    thread.join(timeout=SQL_TIMEOUT)

    if thread.is_alive():
        return None, None, f"SQL Timeout:\n{sql}"

    if result_container["error"]:
        return None, None, result_container["error"]

    return result_container["result"], result_container["columns"], None


def check_equivalence(pred_sql: str, gold_sql: str, db_path: str, pool_manager: ConnectionPoolManager = None) -> bool:
    """Check if predicted SQL produces same result as gold SQL."""
    try:
        pred_result, _, pred_err = execute_sql_safe(db_path, pred_sql, pool_manager)
        if pred_err:
            return False
        gold_result, _, gold_err = execute_sql_safe(db_path, gold_sql, pool_manager)
        if gold_err:
            return False
        return set(map(tuple, pred_result)) == set(map(tuple, gold_result))
    except Exception:
        return False


RETRY_PROMPT = """
Your previous response did not follow the required format. Please strictly follow these rules:

1. Always start with <think>...</think> to show your reasoning
2. For exploration: use <sql>YOUR_QUERY</sql> to execute a query
3. For final answer: use <solution>YOUR_FINAL_SQL</solution>

Example intermediate step:
<think>I need to check the table structure first.</think>
<sql>SELECT * FROM movies LIMIT 5;</sql>

Example final step:
<think>Based on my analysis, the answer is...</think>
<solution>SELECT movie_title FROM movies WHERE year = 2020;</solution>

Now please continue with the correct format:

remember:1. (very important!)the execution result of your generated sql is unknown before it's executed, don't try to guess the execution result of your generated sql and you mustn't
2. don't generate content outside of the specified tags, all your generated content must be wrapped within <think></think>, <sql></sql>, or <solution></solution> tags
3. don't copy the execution result of the sql wrapped by <observation></observation> tag into your generated content wrapped by <think></think> tag
"""


async def run_episode(ex: dict, teacher, db_path: str, max_turns: int = 6, pool_manager: ConnectionPoolManager = None) -> list | None:
    """
    Run one episode of multi-turn SQL generation.
    Returns trajectory list if successful (EX pass), None otherwise.
    """
    history = []
    db_file = f"{db_path}/{ex['db_id']}/{ex['db_id']}.sqlite"
    ex_id = ex.get("id", "?")

    for turn in range(1, max_turns + 1):
        step_ok = False
        retry_hint = ""

        for attempt in range(MAX_STEP_RETRY):
            logger.debug(f"[Ex {ex_id}] Turn {turn}, Attempt {attempt+1}/{MAX_STEP_RETRY}")
            prompt = ex["prompt"] + "\n\n" + render_history(history) + retry_hint
            try:
                resp = await teacher.generate(prompt)
                logger.debug(f"[Ex {ex_id}] Response length: {len(resp)}")
                logger.debug(f"[Ex {ex_id}] Full response:\n{resp}")
            except Exception as e:
                logger.warning(f"[Ex {ex_id}] Teacher error: {e}")
                return None

            parsed = parse_step(resp)
            if not parsed["ok"]:
                logger.info(f"[Ex {ex_id}] Turn {turn} parse failed, retrying...")
                retry_hint = RETRY_PROMPT
                continue

            step_ok = True
            if parsed["is_final"]:
                logger.info(f"[Ex {ex_id}] Turn {turn} -> FINAL solution")
                history.append({
                    "turn": turn,
                    "think": parsed["think"],
                    "sql": None,
                    "observation": None,
                    "solution": parsed["solution"],
                    "is_final": True,
                })
            else:
                logger.info(f"[Ex {ex_id}] Turn {turn} -> SQL: {parsed['sql'][:80]}...")
                result, columns, error = execute_sql_safe(db_file, parsed["sql"], pool_manager)
                if error:
                    logger.debug(f"[Ex {ex_id}] SQL error: {error}")
                turns_left = max_turns - turn
                obs = render_observation(result, columns, error, parsed["sql"], turns_left)
                history.append({
                    "turn": turn,
                    "think": parsed["think"],
                    "sql": parsed["sql"],
                    "observation": obs,
                    "solution": None,
                    "is_final": False,
                })
            break

        if not step_ok:
            logger.warning(f"[Ex {ex_id}] Turn {turn} failed after {MAX_STEP_RETRY} retries")
            return None
        if history[-1]["is_final"]:
            break

    if not history or not history[-1]["is_final"]:
        logger.warning(f"[Ex {ex_id}] No final solution after {max_turns} turns")
        return None

    # EX check
    final_sql = history[-1]["solution"]
    passed = check_equivalence(final_sql, ex["sql"], db_file, pool_manager)
    if not passed:
        logger.info(f"[Ex {ex_id}] EX check FAILED")
        return None

    logger.info(f"[Ex {ex_id}] EX check PASSED ({len(history)} turns)")
    return history
