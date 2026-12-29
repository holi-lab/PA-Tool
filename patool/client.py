"""Chat requests to a vLLM server or to OpenRouter."""

import asyncio
import os
import re

from openai import AsyncOpenAI

THINKING = re.compile(r"<think>.*?</think>", re.DOTALL)


class ChatClient:
    def __init__(self, model, base_url, api_key=None, concurrency=32, disable_reasoning=True, **sampling):
        self.is_openrouter = "openrouter.ai" in base_url
        if api_key is None:
            api_key = os.environ["OPENROUTER_API_KEY"] if self.is_openrouter else os.getenv("VLLM_API_KEY", "EMPTY")
        self.retries = 10 if self.is_openrouter else 2
        self.api = AsyncOpenAI(base_url=base_url, api_key=api_key, max_retries=self.retries)
        self.model = model
        self.limit = asyncio.Semaphore(concurrency)
        self.options = {name: value for name, value in sampling.items() if value is not None}
        if disable_reasoning and self.is_openrouter:
            self.options["reasoning"] = {"effort": "none"}
        elif disable_reasoning:
            self.options["chat_template_kwargs"] = {"enable_thinking": False}

    async def complete(self, prompt, **params):
        """Send one request and return the text of every answer."""
        messages = [{"role": "user", "content": prompt}]
        async with self.limit:
            for _ in range(self.retries + 1):
                response = await self.api.chat.completions.create(
                    model=self.model, messages=messages, **params, extra_body=self.options)
                # OpenRouter reports some errors inside a normal reply.
                if response.choices and response.choices[0].finish_reason != "error":
                    return [THINKING.sub("", choice.message.content or "") for choice in response.choices]
                await asyncio.sleep(1)
        raise RuntimeError("The server replied without an answer")

    async def sample(self, prompt, n, seed, **params):
        if self.is_openrouter:  # gives one answer per request
            batches = await asyncio.gather(*(self.complete(prompt, seed=seed + i, **params) for i in range(n)))
            return [batch[0] for batch in batches]
        return await self.complete(prompt, n=n, seed=seed, **params)
