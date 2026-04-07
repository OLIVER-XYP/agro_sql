import asyncio
import random
from openai import AsyncOpenAI


class TeacherClient:
    def __init__(
        self,
        api_base: str,
        api_key: str,
        model: str,
        max_concurrent: int = 12,
        max_retries: int = 5,
        timeout_s: float = 120.0,
    ):
        self._client = AsyncOpenAI(base_url=api_base, api_key=api_key)
        self._model = model
        self._sem = asyncio.Semaphore(max_concurrent)
        self._max_retries = max_retries
        self._timeout_s = timeout_s

    async def generate(
        self,
        prompt: str,
        temperature: float = 0.6,
        top_p: float = 0.95,
        max_tokens: int = 4096,
    ) -> str:
        async with self._sem:
            for attempt in range(self._max_retries):
                try:
                    resp = await asyncio.wait_for(
                        self._client.chat.completions.create(
                            model=self._model,
                            messages=[{"role": "user", "content": prompt}],
                            temperature=temperature,
                            top_p=top_p,
                            max_tokens=max_tokens,
                        ),
                        timeout=self._timeout_s,
                    )
                    return resp.choices[0].message.content
                except Exception as e:
                    if attempt == self._max_retries - 1:
                        raise
                    wait = min(10.0, (2 ** attempt)) * (0.5 + random.random() * 0.5)
                    print(f"[Teacher] Error: {e!r}, retry in {wait:.1f}s")
                    await asyncio.sleep(wait)
        raise RuntimeError("Teacher call failed")
