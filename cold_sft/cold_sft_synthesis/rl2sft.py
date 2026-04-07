import argparse
import json
import re
from pathlib import Path


INPUT_PATH = Path("bird") / "bird_train.json"
OUTPUT_PATH = Path("bird_sft_train.json")

USER_BLOCK_PATTERN = re.compile(
    r"\{db_details\}:(.*?)\{external_knowledge\}:(.*?)\{question\}:(.*)",
    re.S,
)
EXAMPLE_BLOCK_PATTERN = re.compile(
    r"\n*------------------------ START OF EXAMPLE ------------------------.*?"
    r"------------------------ END OF EXAMPLE ------------------------\n*",
    re.S,
)


def clean_section(text: str) -> str:
    """Trim whitespace and drop a trailing ';;' delimiter if present."""
    cleaned = text.strip()
    if cleaned.endswith(";;"):
        cleaned = cleaned[:-2].rstrip()
    return cleaned


def extract_sections(user_content: str) -> tuple[str, str, str]:
    """Pull db_details, external_knowledge, and question from the user message block."""
    match = USER_BLOCK_PATTERN.search(user_content)
    if not match:
        raise ValueError(f"Unable to parse user content: {user_content[:80]}...")

    db_details, external_knowledge, question = match.groups()
    return (
        clean_section(db_details),
        clean_section(external_knowledge),
        question.strip(),
    )


def build_prompt(template: str, db_details: str, external_knowledge: str, question: str) -> str:
    """Fill the system template with concrete values from the user block."""
    prompt = template.replace("{db_details}", db_details)
    prompt = prompt.replace("{external_knowledge}", external_knowledge)
    prompt = prompt.replace("{question}", question)
    suffix = (
        "**Remember**:1. (very important!)the execution result of your generated sql is "
        "unknown before it's executed, don't try to guess the execution result of "
        "your generated sql and you mustn't generate the content in <observation>"
        "</observation> tag by yourself.\n"
        "2. (very important!)don't generate content outside of the specified tags, all your generated content "
        "must be wrapped within <think></think>, <sql></sql>, or <solution></solution> tags.\n"
        "3. (very important!)don't copy the execution result of the sql wrapped by <observation></observation> "
        "tag into your generated content wrapped by <think></think> tag.\n"
    )
    return prompt + suffix


def strip_example_block(template: str, drop_examples: bool) -> str:
    """Optionally remove the hardcoded example section from the template."""
    if not drop_examples:
        return template
    return EXAMPLE_BLOCK_PATTERN.sub("\n", template)


def main(drop_examples: bool = True) -> None:
    data = json.loads(INPUT_PATH.read_text(encoding="utf-8"))

    converted = []
    for entry in data:
        system_template = strip_example_block(entry["prompt"][0]["content"], drop_examples)
        user_content = entry["prompt"][1]["content"]

        db_details, external_knowledge, question = extract_sections(user_content)
        prompt = build_prompt(system_template, db_details, external_knowledge, question)

        converted.append(
            {
                "db_id": entry["db_id"],
                "prompt": prompt,
                "sql": entry["sql"],
            }
        )

    OUTPUT_PATH.write_text(json.dumps(converted, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {len(converted)} records to {OUTPUT_PATH}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert RL trajectories to SFT format.")
    parser.add_argument(
        "--keep-example",
        action="store_true",
        help="Keep the example block in the prompt instead of removing it.",
    )
    args = parser.parse_args()

    main(drop_examples=not args.keep_example)
