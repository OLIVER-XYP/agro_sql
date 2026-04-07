import argparse
import json
import re
import asyncio
import random
from tqdm.asyncio import tqdm_asyncio


def parse_response(response):

    pattern = r"```(?:sql)?\s*(.*?)\s*```"
    sql_blocks = re.findall(pattern, response, re.DOTALL | re.IGNORECASE)
    
    if sql_blocks:
        return sql_blocks[-1].strip()
    
    cleaned_response = response.strip().strip("'\"")
    if re.search(r"^\s*SELECT", cleaned_response, re.IGNORECASE):
        return cleaned_response
 
    fallback_match = re.search(r"(SELECT\s+.*)", cleaned_response, re.DOTALL | re.IGNORECASE)
    if fallback_match:
        return fallback_match.group(1).strip()

    return ""


async def openai_generate(client, prompts, opt):
    """Generate responses using OpenAI-compatible API with concurrency control."""

    semaphore = asyncio.Semaphore(opt.concurrent_requests)

    # Flatten: create (prompt_idx, sample_idx) pairs for true parallelism
    tasks_info = [(i, j) for i in range(len(prompts)) for j in range(opt.n)]

    async def generate_one(prompt_idx, sample_idx):
        """Generate one sample for one prompt."""
        prompt = prompts[prompt_idx]
        retry_count = 0
        while retry_count < opt.max_retries:
            try:
                async with semaphore:
                    response = await asyncio.wait_for(
                        client.chat.completions.create(
                            model=opt.api_model,
                            messages=[{"role": "user", "content": prompt}],
                            temperature=opt.temperature,
                            max_completion_tokens=opt.max_tokens,
                            n=1,
                        ),
                        timeout=opt.timeout
                    )
                return (prompt_idx, sample_idx, response.choices[0].message.content or "")
            except asyncio.TimeoutError:
                retry_count += 1
                print(f"[{prompt_idx}:{sample_idx}] Timeout, retry {retry_count}/{opt.max_retries}")
                await asyncio.sleep(random.uniform(2, 5))
            except Exception as e:
                retry_count += 1
                print(f"[{prompt_idx}:{sample_idx}] Error: {e}, retry {retry_count}/{opt.max_retries}")
                await asyncio.sleep(random.uniform(5, 15))
        return (prompt_idx, sample_idx, "")

    # Run all tasks concurrently
    tasks = [generate_one(i, j) for i, j in tasks_info]
    results = await tqdm_asyncio.gather(*tasks, desc=f"Generating ({len(prompts)} prompts × {opt.n} samples)")

    # Reassemble results by prompt
    all_responses = [[""] * opt.n for _ in range(len(prompts))]
    for prompt_idx, sample_idx, content in results:
        all_responses[prompt_idx][sample_idx] = content

    return all_responses


def vllm_generate(llm, tokenizer, prompts, opt):
    """Generate responses using vLLM."""
    from vllm import SamplingParams

    model_path = opt.pretrained_model_name_or_path
    if "Qwen2.5-" in model_path or "OmniSQL-" in model_path:
        stop_token_ids = [151645]
    elif "deepseek-coder-" in model_path:
        stop_token_ids = [32021]
    elif "DeepSeek-Coder-V2" in model_path:
        stop_token_ids = [100001]
    elif "OpenCoder-" in model_path:
        stop_token_ids = [96539]
    elif "Meta-Llama-" in model_path:
        stop_token_ids = [128009, 128001]
    elif "granite-" in model_path or "starcoder2-" in model_path:
        stop_token_ids = [0]
    elif "Codestral-" in model_path or "Mixtral-" in model_path:
        stop_token_ids = [2]
    else:
        print("Use Qwen2.5's stop tokens by default.")
        stop_token_ids = [151645]

    print("stop_token_ids:", stop_token_ids)

    sampling_params = SamplingParams(
        temperature=opt.temperature,
        max_tokens=opt.max_tokens,
        n=opt.n,
        stop_token_ids=stop_token_ids
    )
    
    if tokenizer.chat_template is None:
        tokenizer.chat_template = "{% for message in messages %}{% if loop.first and messages[0]['role'] != 'system' %}{{ '<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n' }}{% endif %}{{'<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>' + '\n'}}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}"
    
    chat_prompts = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": p}],
            add_generation_prompt=True,
            tokenize=False
        ) for p in prompts
    ]

    outputs = llm.generate(chat_prompts, sampling_params)

    results = []
    for output in outputs:
        samples = [o.text for o in output.outputs]
        results.append(samples)
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    # Common arguments
    parser.add_argument("--input_file", type=str, required=True, help="Input JSON file path")
    parser.add_argument("--output_file", type=str, required=True, help="Output JSON file path")
    parser.add_argument("--n", type=int, default=4, help="Number of generated responses per prompt")
    parser.add_argument("--temperature", type=float, default=1.0, help="Sampling temperature")
    parser.add_argument("--max_tokens", type=int, default=8192, help="Max output tokens")

    # Backend selection
    parser.add_argument("--backend", type=str, default="vllm", choices=["vllm", "openai"],
                        help="Backend: vllm or openai")

    # vLLM arguments
    parser.add_argument("--pretrained_model_name_or_path", type=str, default="")
    parser.add_argument("--tensor_parallel_size", type=int, default=4)
    parser.add_argument("--max_model_len", type=int, default=16384)
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.92)

    # OpenAI API arguments
    parser.add_argument("--api_base_url", type=str, default=None, help="API base URL")
    parser.add_argument("--api_key", type=str, default=None, help="API key")
    parser.add_argument("--api_model", type=str, default="gpt-4", help="API model name")
    parser.add_argument("--concurrent_requests", type=int, default=64, help="Max concurrent API requests")
    parser.add_argument("--timeout", type=float, default=300.0, help="Request timeout in seconds")
    parser.add_argument("--max_retries", type=int, default=10, help="Max retries per request")

    opt = parser.parse_args()
    print(opt)

    with open(opt.input_file, 'r', encoding='utf-8') as f:
        input_dataset = json.load(f)
    prompts = [data["input_seq"] for data in input_dataset]

    if opt.backend == "vllm":
        from vllm import LLM
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(opt.pretrained_model_name_or_path, trust_remote_code=True)
        llm = LLM(
            model=opt.pretrained_model_name_or_path,
            dtype="bfloat16",
            tensor_parallel_size=opt.tensor_parallel_size,
            max_model_len=opt.max_model_len,
            gpu_memory_utilization=opt.gpu_memory_utilization,
            swap_space=42,
            enforce_eager=True,
            disable_custom_all_reduce=True,
            trust_remote_code=True
        )
        all_responses = vllm_generate(llm, tokenizer, prompts, opt)

    elif opt.backend == "openai":
        from openai import AsyncOpenAI

        client = AsyncOpenAI(base_url=opt.api_base_url, api_key=opt.api_key)
        all_responses = asyncio.run(openai_generate(client, prompts, opt))

    # Build results
    results = []
    for data, responses in zip(input_dataset, all_responses):
        sqls = [parse_response(r) for r in responses]
        data["responses"] = responses
        data["pred_sqls"] = sqls
        results.append(data)

    with open(opt.output_file, "w", encoding="utf-8") as f:
        json.dump(results, indent=2, ensure_ascii=False, fp=f)

    print(f"Results saved to {opt.output_file}")
