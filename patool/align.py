"""PA-Tool: rename tools and their parameters to names that a model already knows."""

import asyncio
from concurrent.futures import ThreadPoolExecutor

from patool.client import ChatClient
from patool.generation import generate_names
from patool.selection import select_names


def align_tools(
    tools,
    model,
    base_url="http://localhost:8000/v1",
    api_key=None,
    *,
    n=32,
    temperature=0.4,
    max_tokens=512,
    seed=42,
    alpha=0.2,
    concurrency=32,
    disable_reasoning=True,
    top_p=1.0,
    top_k=0,
    repetition_penalty=1.0,
):
    """Return the tools with "aligned_name", "peakedness" and "candidates" added to each.

    tools: dicts with "name" and "description". A parameter also has "component_type": "parameter"
        and a "context" with the "tool_name" and "tool_description" of its tool.
    model, base_url: the model on a vLLM server, or on OpenRouter with https://openrouter.ai/api/v1.
    api_key: by default OPENROUTER_API_KEY for OpenRouter, and VLLM_API_KEY for a vLLM server that needs one.
    n, temperature, max_tokens, seed: sampling of the candidate names.
    alpha: two names are similar if their edit distance is at most alpha * the longest candidate.
    concurrency: requests sent at the same time.
    disable_reasoning: ask reasoning models to answer without thinking.
    top_p, top_k, repetition_penalty: sent with every request. None leaves a value to the server.
    """
    tools = list(tools)
    for tool in tools:
        check(tool)

    async def generate():
        client = ChatClient(
            model, base_url, api_key, concurrency, disable_reasoning,
            top_p=top_p, top_k=top_k, repetition_penalty=repetition_penalty,
        )
        try:
            return await generate_names(client, tools, n, temperature, max_tokens, seed)
        finally:
            await client.api.close()

    components = wait(generate())

    # Tool names have to differ from each other, parameter names only within their tool.
    groups = {}
    for index, component in enumerate(components):
        is_parameter = component.get("component_type") == "parameter"
        tool = component.get("context", {}).get("tool_name") if is_parameter else None
        groups.setdefault((is_parameter, tool), []).append(index)
    aligned = [None] * len(tools)
    for indices in groups.values():
        selected = select_names([components[index] for index in indices], alpha)
        for index, component in zip(indices, selected):
            aligned[index] = {
                **tools[index],
                "aligned_name": component["new_name"],
                "peakedness": component["score"],
                "candidates": component["candidates"],
            }
    return aligned


def check(tool):
    for key in ("name", "description"):
        if not str(tool.get(key) or "").strip():
            raise ValueError(f"Every item needs a {key}: {tool}")
    if tool.get("component_type", "tool") not in {"tool", "parameter"}:
        raise ValueError(f"component_type has to be tool or parameter: {tool}")


def wait(coroutine):
    """Run a coroutine to its end, also where an event loop is already running, as in a notebook."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coroutine)
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coroutine).result()
