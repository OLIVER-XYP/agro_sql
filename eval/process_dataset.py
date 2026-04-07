"""
Process dataset for multi-turn agentic text2sql evaluation.

Generates prompts in multi-turn format with system and user messages.
Supports multiple datasets: Spider, BIRD, Spider2.0, Spider-DK, Spider-Realistic,
Spider-Syn, EHRSQL, ScienceBenchmark.

Output format:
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
"""

import json
import sqlite3
import os
from tqdm import tqdm
import re
import argparse
from collections import OrderedDict
import ijson

# Optional: BM25 retrieval for relevant database values
try:
    from pyserini.search.lucene import LuceneSearcher
    from nltk.tokenize import word_tokenize
    from nltk import ngrams
    HAS_RETRIEVAL = True
except ImportError:
    HAS_RETRIEVAL = False
    print("Warning: pyserini or nltk not installed. BM25 retrieval disabled.")

SQL_RESERVED_WORDS = {'IDENTIFIED', 'FOREIGN', 'CONSTRAINT', 'USER', 'POSITION', 'DESCRIBE', 'CHECK', 'RECURSIVE', 'REAL', 'CONTINUE', 'GLOBAL', 'RLIKE', 'INSENSITIVE', 'BOOLEAN', 'CHAR', 'ROLE', 'CASE', 'SCHEMA', 'CLOB', 'RESIGNAL', 'ROW', 'DEC', 'TOP', 'EXCEPT', 'SENSITIVE', 'OUT', 'RENAME', 'READS', 'BLOB', 'INT', 'EXTERNAL', 'LOCALTIMESTAMP', 'DECLARE', 'DO', 'AS', 'OVER', 'CONDITION', 'SELECT', 'SAVEPOINT', 'WITHIN', 'ELSEIF', 'UNLOCK', 'DATABASE', 'TRIGGER', 'ACCESS', 'FALSE', 'BREAK', 'ITERATE', 'SMALLINT', 'ASC', 'YEAR', 'DELETE', 'ROLLBACK', 'ON', 'ESCAPE', 'CREATE', 'MONTH', 'SPECIFIC', 'SESSION', 'SQLSTATE', 'HOLD', 'SET', 'EXPLAIN', 'RETURN', 'ROWNUM', 'BINARY', 'SYSDATE', 'SQLWARNING', 'EXTEND', 'CAST', 'FOR', 'TERMINATED', 'VIEW', 'TRAILING', 'HOUR', 'VARYING', 'RESTRICT', 'RIGHT', 'DISTINCT', 'JOIN', 'UNKNOWN', 'VALUES', 'TABLE', 'OR', 'DOUBLE', 'DROP', 'COMMIT', 'PRECISION', 'LANGUAGE', 'START', 'INTERSECT', 'IGNORE', 'NULL', 'CURRENT_DATE', 'LOCK', 'INTO', 'NEW', 'DESC', 'STATIC', 'MODIFIES', 'GRANT', 'VALUE', 'LIMIT', 'MODULE', 'DATE', 'LOCALTIME', 'PERCENT', 'REPEAT', 'FULL', 'USAGE', 'ORDER', 'WHEN', 'PRIMARY', 'BETWEEN', 'CURSOR', 'DECIMAL', 'HAVING', 'IF', 'FILTER', 'INDEX', 'ILIKE', 'VARCHAR', 'EXEC', 'USING', 'ROWS', 'PLACING', 'WHILE', 'EXECUTE', 'EACH', 'LEFT', 'FLOAT', 'COLLATE', 'CURRENT_TIME', 'OPEN', 'RANGE', 'CROSS', 'FUNCTION', 'TIME', 'BOTH', 'NOT', 'CONVERT', 'NCHAR', 'KEY', 'DEFAULT', 'LIKE', 'ANALYZE', 'EXISTS', 'IN', 'BIT', 'INOUT', 'SUM', 'NUMERIC', 'AFTER', 'LEAVE', 'INSERT', 'TO', 'COUNT', 'THEN', 'BEFORE', 'OUTER', 'COLUMN', 'ONLY', 'END', 'PROCEDURE', 'OFFSET', 'ADD', 'INNER', 'RELEASE', 'FROM', 'DAY', 'NO', 'CALL', 'BY', 'LOCAL', 'ZONE', 'TRUE', 'EXIT', 'LEADING', 'INTEGER', 'MERGE', 'OLD', 'AVG', 'MIN', 'SQL', 'LOOP', 'SIGNAL', 'REFERENCES', 'MINUTE', 'UNIQUE', 'GENERATED', 'ALL', 'MATCH', 'CASCADE', 'UNION', 'COMMENT', 'FETCH', 'UNDO', 'UPDATE', 'WHERE', 'ELSE', 'PARTITION', 'BIGINT', 'CHARACTER', 'CURRENT_TIMESTAMP', 'ALTER', 'INTERVAL', 'REVOKE', 'CONNECT', 'WITH', 'TIMESTAMP', 'GROUP', 'BEGIN', 'CURRENT', 'REGEXP', 'NATURAL', 'SOME', 'SQLEXCEPTION', 'MAX', 'SUBSTRING', 'OF', 'AND', 'REPLACE', 'IS'}
SPECIAL_CHARS_PATTERN = re.compile(r'[^a-zA-Z0-9_]')


def load_json_file(file):
    """Load JSON file using ijson for memory efficiency."""
    dataset = []
    with open(file, 'r', encoding='utf-8') as f:
        objects = ijson.items(f, 'item')
        for obj in tqdm(objects, desc=f"Loading {os.path.basename(file)}"):
            dataset.append(obj)
    return dataset


def load_prompt_templates(template_dir):
    """Load system and user prompt templates from files."""
    system_template_path = os.path.join(template_dir, "system_prompt_template.txt")
    user_template_path = os.path.join(template_dir, "user_prompt_template.txt")

    with open(system_template_path, 'r', encoding='utf-8') as f:
        system_template = f.read()

    with open(user_template_path, 'r', encoding='utf-8') as f:
        user_template = f.read()

    return system_template, user_template


def needs_backticks(identifier):
    """Check if identifier needs backticks."""
    if identifier.upper() in SQL_RESERVED_WORDS:
        return True
    if SPECIAL_CHARS_PATTERN.search(identifier):
        return True
    return False


def format_identifier(identifier):
    """Format identifier with backticks if needed."""
    if needs_backticks(identifier):
        return f'`{identifier}`'
    return identifier


def sample_table_values(db_file_path, table_names, limit_num):
    """Sample example values from database tables."""
    db_values_dict = dict()

    try:
        conn = sqlite3.connect(db_file_path)
        cursor = conn.cursor()

        for table_name in table_names:
            try:
                cursor.execute(f"PRAGMA table_info(`{table_name}`);")
                columns = cursor.fetchall()
                column_names = [column[1] for column in columns]

                for column_name in column_names:
                    query = f"""
                    SELECT `{column_name}`
                    FROM (
                        SELECT DISTINCT `{column_name}`
                        FROM `{table_name}`
                        WHERE `{column_name}` IS NOT NULL and `{column_name}` != ''
                    ) AS unique_values
                    LIMIT {limit_num};
                    """
                    cursor.execute(query)
                    values = cursor.fetchall()
                    values = [value[0] for value in values]

                    # Truncate long strings
                    for idx in range(len(values)):
                        if isinstance(values[idx], str):
                            values[idx] = values[idx][:40]

                    if len(values) > 0:
                        db_values_dict[f"{table_name}.{column_name}".lower()] = values
            except Exception:
                continue

        cursor.close()
        conn.close()
    except Exception as e:
        print(f"Warning: Could not sample values from {db_file_path}: {e}")

    return db_values_dict


def obtain_db_details(db_info, sampled_db_values_dict, relevant_db_values_dict=None):
    """
    Generate database schema DDL for prompt.

    Always includes all columns (no random sampling for evaluation).
    """
    if relevant_db_values_dict is None:
        relevant_db_values_dict = {}

    db_details = []

    # Ensure all required fields exist
    if not all(k in db_info for k in ["column_names_original", "column_names", "column_types"]):
        return ""

    assert len(db_info["column_names_original"]) == len(db_info["column_names"]) == len(db_info["column_types"])

    # Include all columns for evaluation
    used_column_idx_list = list(range(len(db_info["column_names_original"])))

    for outer_table_idx, table_name in enumerate(db_info["table_names_original"]):
        column_info_list = []
        pk_columns = []
        fk_info = []

        for column_idx, ((inner_table_idx, column_name), (_, column_comment), column_type) in enumerate(zip(
            db_info["column_names_original"], db_info["column_names"], db_info["column_types"]
        )):
            if inner_table_idx == outer_table_idx:
                if column_idx not in used_column_idx_list:
                    continue

                # Collect example values
                column_values = []
                key = f"{table_name}.{column_name}".lower()
                if key in relevant_db_values_dict:
                    column_values.extend(relevant_db_values_dict[key])
                if key in sampled_db_values_dict:
                    column_values.extend(sampled_db_values_dict[key])
                column_values = list(dict.fromkeys(column_values))[:6]  # Dedup and limit

                # Build column info string
                if column_name.lower() in [column_comment.lower(), column_comment.lower().replace(" ", "_"), column_comment.lower().replace(" ", "")] \
                    or column_comment.strip() == "":
                    column_info = f'    {format_identifier(column_name)} {column_type},'
                    if len(column_values) > 0:
                        column_info += f" -- example: {column_values}"
                else:
                    column_info = f'    {format_identifier(column_name)} {column_type}, -- {column_comment}'
                    if len(column_values) > 0:
                        column_info += f", example: {column_values}"

                column_info_list.append(column_info)

                # Collect primary key columns
                for primary_keys_idx in db_info.get("primary_keys", []):
                    if isinstance(primary_keys_idx, int):
                        if column_idx == primary_keys_idx:
                            pk_columns.append(column_name)
                    elif isinstance(primary_keys_idx, list):
                        if column_idx in primary_keys_idx:
                            pk_columns.append(column_name)

                # Collect foreign key info
                for (source_column_idx, target_column_idx) in db_info.get("foreign_keys", []):
                    if column_idx == source_column_idx:
                        source_table_idx = db_info["column_names_original"][source_column_idx][0]
                        source_table_name = db_info["table_names_original"][source_table_idx]
                        source_column_name = db_info["column_names_original"][source_column_idx][1]
                        target_table_idx = db_info["column_names_original"][target_column_idx][0]
                        target_table_name = db_info["table_names_original"][target_table_idx]
                        target_column_name = db_info["column_names_original"][target_column_idx][1]
                        fk_info.append(f'    CONSTRAINT fk_{source_table_name.lower().replace(" ", "_")}_{source_column_name.lower().replace(" ", "_")} FOREIGN KEY ({format_identifier(source_column_name)}) REFERENCES {format_identifier(target_table_name)} ({format_identifier(target_column_name)}),')

        if len(column_info_list) > 0:
            pk_columns = list(OrderedDict.fromkeys(pk_columns))
            if len(pk_columns) > 0:
                pk_info = ['    PRIMARY KEY (' + ', '.join([f'{format_identifier(column_name)}' for column_name in pk_columns]) + '),']
            else:
                pk_info = []
            fk_info = list(OrderedDict.fromkeys(fk_info))

            table_ddl = f'CREATE TABLE {format_identifier(table_name)} (\n'
            table_ddl += "\n".join(column_info_list + pk_info + fk_info)
            if table_ddl.endswith(","):
                table_ddl = table_ddl[:-1]  # Remove trailing comma
            table_ddl += "\n);"

            db_details.append(table_ddl)

    return "\n\n".join(db_details)


# BM25 retrieval functions (optional)
def calculate_substring_match_percentage(query, target):
    """Calculate max substring match percentage."""
    query = query.lower()
    target = target.lower()

    substrings = []
    for i in range(len(query)):
        for j in range(i + 1, len(query) + 1):
            substrings.append(query[i:j])

    matching = [len(s) for s in substrings if s in target]
    if not matching:
        return 0
    return max(matching) / len(query)


def retrieve_relevant_hits(searcher, queries):
    """Retrieve relevant hits using BM25."""
    queries = list(dict.fromkeys(queries))
    q_ids = [f"{idx}" for idx in range(len(queries))]

    query2hits = dict()
    search_results = searcher.batch_search(queries, q_ids, k=10, threads=60)
    for query, q_id in zip(queries, q_ids):
        hits = search_results[q_id]
        # Get unique docids
        unique_docids = list(dict.fromkeys([hit.docid for hit in hits]))
        # Fetch documents and parse JSON
        hits = [json.loads(searcher.doc(docid).raw()) for docid in unique_docids]
        query2hits[query] = hits

    return query2hits


def retrieve_question_related_db_values(hits, question):
    """Filter and rank relevant database values."""
    high_score_hits = []
    for idx, hit in enumerate(hits):
        parts = hit["id"].split("-**-")
        if len(parts) < 2:
            continue
        table_name, column_name = parts[0], parts[1]
        score = calculate_substring_match_percentage(hit["contents"], question)
        if score > 0.85:
            high_score_hits.append({
                "table_dot_column_lower_case": f"{table_name}.{column_name}".lower(),
                "db_value": hit["contents"],
                "score": score,
                "index": idx,
            })

    high_score_hits = sorted(high_score_hits, key=lambda x: (x["score"], len(x["db_value"]), x["index"]), reverse=True)
    high_score_hits = high_score_hits[:20]

    relevant_db_values_dict = dict()
    for hit in high_score_hits:
        key = hit["table_dot_column_lower_case"]
        if key in relevant_db_values_dict:
            relevant_db_values_dict[key].append(hit["db_value"])
        else:
            relevant_db_values_dict[key] = [hit["db_value"]]

    return relevant_db_values_dict


def obtain_n_grams(sequence, max_n):
    """Generate n-grams from sequence."""
    if not HAS_RETRIEVAL:
        return []
    tokens = word_tokenize(sequence)
    all_n_grams = []
    for n in range(1, max_n + 1):
        all_n_grams.extend([" ".join(gram) for gram in ngrams(tokens, n)])
    return all_n_grams


def deduplicate_dicts(dict_list):
    """Deduplicate list of dicts."""
    seen = set()
    unique_dicts = []
    for d in dict_list:
        dict_tuple = frozenset(d.items())
        if dict_tuple not in seen:
            seen.add(dict_tuple)
            unique_dicts.append(d)
    return unique_dicts


def prepare_prompt(
    data,
    db_info,
    sampled_db_values_dict,
    system_template,
    user_template,
    question_key="question",
    ek_key="external_knowledge",
    gold_sql_key="query",
    db_id2relevant_hits=None
):
    """
    Prepare multi-turn prompt for a single data sample.

    Returns:
        dict with db_id, prompt (list of messages), and sql (gold SQL)
    """
    # Get question
    question = data.get(question_key, "")

    # Get external knowledge
    external_knowledge = data.get(ek_key, "").strip()

    # Get relevant database values via BM25 (optional)
    relevant_db_values_dict = {}
    if db_id2relevant_hits and HAS_RETRIEVAL:
        full_question = external_knowledge + "\n" + question if external_knowledge else question
        queries = obtain_n_grams(full_question, 8) + [full_question]
        queries = list(dict.fromkeys(queries))
        hits = []
        for query in queries:
            if query in db_id2relevant_hits.get(data["db_id"], {}):
                hits.extend(db_id2relevant_hits[data["db_id"]][query])
        hits = deduplicate_dicts(hits)
        relevant_db_values_dict = retrieve_question_related_db_values(hits, full_question)

    # Generate schema DDL
    db_details = obtain_db_details(db_info, sampled_db_values_dict, relevant_db_values_dict)

    # Build user prompt
    user_content = user_template.format(
        db_details=db_details,
        question=question
    )

    # Add external knowledge if present
    if external_knowledge:
        user_content += f"\n**External Knowledge**:\n{external_knowledge}\n"

    # Build prompt messages
    prompt = [
        {"role": "system", "content": system_template},
        {"role": "user", "content": user_content}
    ]

    # Get gold SQL
    gold_sql = data.get(gold_sql_key, "")

    return {
        "db_id": data["db_id"],
        "prompt": prompt,
        "sql": gold_sql
    }


def get_dataset_config(source):
    """
    Get dataset-specific configuration.

    Returns:
        dict with question_key, ek_key, gold_sql_key
    """
    configs = {
        "spider": {
            "question_key": "question",
            "ek_key": "external_knowledge",  # Will be empty
            "gold_sql_key": "query",
        },
        "bird": {
            "question_key": "question",
            "ek_key": "evidence",
            "gold_sql_key": "SQL",
        },
        "spider2.0": {
            "question_key": "question",
            "ek_key": "external_knowledge",
            "gold_sql_key": "query",  # May be empty
        },
        "spider_dk": {
            "question_key": "question",
            "ek_key": "external_knowledge",
            "gold_sql_key": "query",
        },
        "spider_realistic": {
            "question_key": "question",
            "ek_key": "external_knowledge",
            "gold_sql_key": "query",
        },
        "spider_syn": {
            "question_key": "SpiderSynQuestion",
            "ek_key": "external_knowledge",
            "gold_sql_key": "query",
        },
        "ehrsql": {
            "question_key": "question",
            "ek_key": "external_knowledge",
            "gold_sql_key": "query",
        },
        "sciencebenchmark": {
            "question_key": "question",
            "ek_key": "external_knowledge",
            "gold_sql_key": "query",
        },
    }

    if source not in configs:
        raise ValueError(f"Unknown source: {source}. Supported: {list(configs.keys())}")

    return configs[source]


def main():
    parser = argparse.ArgumentParser(description="Process dataset for multi-turn text2sql evaluation")
    parser.add_argument("--input_data_file", type=str, required=True, help="Input JSON file path")
    parser.add_argument("--output_data_file", type=str, required=True, help="Output JSON file path")
    parser.add_argument("--db_path", type=str, required=True, help="Database root directory")
    parser.add_argument("--tables", type=str, required=True, help="tables.json file path")
    parser.add_argument("--source", type=str, required=True,
                       choices=["spider", "bird", "spider2.0", "spider_dk", "spider_realistic", "spider_syn", "ehrsql", "sciencebenchmark"],
                       help="Dataset source type")
    parser.add_argument("--template_dir", type=str, default="prompt_template",
                       help="Directory containing prompt templates")
    parser.add_argument("--value_limit_num", type=int, default=2, help="Max example values per column")
    parser.add_argument("--db_content_index_path", type=str, default=None,
                       help="Path to BM25 index for value retrieval (optional)")

    opt = parser.parse_args()
    print(opt)

    # Load prompt templates
    # script_dir = os.path.dirname(os.path.abspath(__file__))
    # template_dir = os.path.join(script_dir, opt.template_dir)
    system_template, user_template = load_prompt_templates(opt.template_dir)
    print(f"Loaded templates from {opt.template_dir}")

    # Get dataset configuration
    config = get_dataset_config(opt.source)
    print(f"Dataset config: {config}")

    # Load dataset
    dataset = load_json_file(opt.input_data_file)
    print(f"Loaded {len(dataset)} samples")

    # Preprocess dataset for special cases
    for data in dataset:
        # Ensure external knowledge field exists
        if config["ek_key"] not in data:
            data[config["ek_key"]] = ""

        # Spider2.0: gold SQL may not be provided
        if opt.source == "spider2.0" and config["gold_sql_key"] not in data:
            data[config["gold_sql_key"]] = ""

    # Load tables info and sample values
    used_db_ids = list(set([data["db_id"] for data in dataset]))
    db_id2sampled_db_values = dict()
    db_id2db_info = dict()

    print("Loading table schemas and sampling values...")
    for db_info in tqdm(load_json_file(opt.tables)):
        db_id = db_info["db_id"]
        if db_id not in used_db_ids:
            continue
        db_file = os.path.join(opt.db_path, db_id, db_id + ".sqlite")
        sampled_db_values_dict = sample_table_values(db_file, db_info["table_names_original"], opt.value_limit_num)
        db_id2sampled_db_values[db_id] = sampled_db_values_dict
        db_id2db_info[db_id] = db_info

    # Optional: Load BM25 index for value retrieval
    db_id2relevant_hits = None
    if opt.db_content_index_path and HAS_RETRIEVAL:
        print("Loading BM25 indexes and retrieving relevant values...")
        batch_db_ids = list(set([data["db_id"] for data in dataset]))

        db_id2searcher = {}
        for db_id in batch_db_ids:
            index_path = os.path.join(opt.db_content_index_path, db_id)
            if os.path.exists(index_path):
                db_id2searcher[db_id] = LuceneSearcher(index_path)

        # Collect all queries
        db_id2queries = {}
        for data in tqdm(dataset, desc="Collecting queries"):
            ek = data.get(config["ek_key"], "").strip()
            question = data.get(config["question_key"], "")
            full_question = ek + "\n" + question if ek else question

            queries = obtain_n_grams(full_question, 8) + [full_question]
            queries = list(set(queries))

            db_id = data["db_id"]
            if db_id in db_id2queries:
                db_id2queries[db_id].extend(queries)
            else:
                db_id2queries[db_id] = queries

        # Retrieve relevant hits
        db_id2relevant_hits = {}
        for db_id in tqdm(batch_db_ids, desc="Retrieving values"):
            if db_id in db_id2searcher:
                db_id2relevant_hits[db_id] = retrieve_relevant_hits(
                    db_id2searcher[db_id],
                    db_id2queries.get(db_id, [])
                )

    # Process each sample
    print("Generating prompts...")
    new_dataset = []
    for data in tqdm(dataset, desc="Processing"):
        db_id = data["db_id"]
        if db_id not in db_id2db_info:
            print(f"Warning: db_id {db_id} not found in tables.json, skipping")
            continue

        result = prepare_prompt(
            data=data,
            db_info=db_id2db_info[db_id],
            sampled_db_values_dict=db_id2sampled_db_values.get(db_id, {}),
            system_template=system_template,
            user_template=user_template,
            question_key=config["question_key"],
            ek_key=config["ek_key"],
            gold_sql_key=config["gold_sql_key"],
            db_id2relevant_hits=db_id2relevant_hits
        )
        new_dataset.append(result)

    # Save output
    with open(opt.output_data_file, "w", encoding="utf-8") as f:
        json.dump(new_dataset, indent=2, ensure_ascii=False, fp=f)

    print(f"Saved {len(new_dataset)} samples to {opt.output_data_file}")


if __name__ == "__main__":
    main()
