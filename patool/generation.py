"""Stage 1: sample candidate names for tools and parameters from their descriptions.

A component is a dict with "name" and "description". Parameters also have
"component_type": "parameter" and a "context" with "tool_name" and "tool_description".
Sampling adds "reference", the greedy answer, and "candidates", the sampled names.
"""

import asyncio
import re
import warnings
from importlib.resources import files

import jinja2
from tqdm.asyncio import tqdm

NAME = re.compile(r"_*[A-Za-z][\w.\-]*", re.ASCII)
LIST_MARKER = re.compile(r"^\s*(?:[-*•+]|\(?\d+[.)])\s+")


async def generate_names(client, components, n, temperature, max_tokens, seed):
    template = jinja2.Template(files("patool").joinpath("prompt.txt").read_text(encoding="utf-8"))

    async def sample(component):
        prompt = template.render(
            component=component.get("component_type", "tool"),
            description=component["description"],
            **component.get("context", {}),
        )
        return {**component, **await sample_names(client, prompt, n, temperature, max_tokens, seed)}

    named = await tqdm.gather(*map(sample, components), desc="Generating names")
    unnamed = sum(not component["candidates"] for component in named)
    if unnamed:
        warnings.warn(f"{unnamed} of {len(named)} descriptions got no usable name from the model")
    return named


async def sample_names(client, prompt, n, temperature, max_tokens, seed):
    shared = {"seed": seed, "max_tokens": max_tokens}
    [reference], answers = await asyncio.gather(
        client.complete(prompt, temperature=0, **shared),
        client.sample(prompt, n, temperature=temperature, **shared),
    )
    return {"reference": read_name(reference), "candidates": [name for name in map(read_name, answers) if name]}


def read_name(answer):
    """Return the name that an answer proposes, or an empty string if it has none."""
    answer = re.sub(r"```[^\n`]*\n", "", answer).replace("```", "")
    lines = [LIST_MARKER.sub("", line) for line in answer.strip().split("\n")]
    # Take the last line that is a single identifier, so that an explanation after the name is
    # ignored. Otherwise the name can be one side of a dash: "name - explanation".
    for parts in (lines, [part for line in lines for part in re.split(r" [-–—] ", line)]):
        texts = [text for text in map(clean_line, parts) if text]
        names = [text for text in texts if NAME.fullmatch(text)]
        if names:
            return to_identifier(names[-1])
    if not texts:
        return ""
    # The name is written as separate words, such as "ISS Tracker". Take the shortest line.
    return to_identifier(min(reversed(texts), key=lambda text: len(text.split()))).strip("_")


def clean_line(line):
    """Reduce a line to the name in it."""
    line = line.replace("\\_", "_")
    signature = re.match(r"\s*(?:def\s+)?([A-Za-z_]\w*)\(", line)  # def get_weather(city):
    if signature:
        return signature[1]
    marked = set(re.findall(r"`([A-Za-z_][\w.\-]*)`", line))  # The name is `get_weather`.
    if len(marked) == 1:
        return marked.pop()
    line = re.split(r"->|=>|→", line)[-1].strip()  # WeatherTool -> get_weather
    if ":" in line:
        first, last = line.split(":")[0].strip("*\"' "), line.split(":")[-1].strip()
        # "get_weather: returns the forecast", but "Tool name: get_weather"
        if "_" in first and NAME.fullmatch(first) and not first.lower().endswith("name") and len(last.split()) > 1:
            return first
        line = last
    line = line.split("=")[-1]  # name = get_weather
    line = re.sub(r"<+[^<>]*>+|\[[^\]]*\]|[\"'`*]", "", line)  # model tags, quotes, Markdown
    line = re.sub(r"\s+", " ", line).strip(" .,;")
    return re.sub(r"\s*\([^()]*\)$", "", line)  # Weather Finder (WF)


def to_identifier(text):
    """Write text as a name that function-calling APIs accept: English letters, digits, _ and -."""
    name = re.sub(r"[^\w\-]+", "_", text)
    usable = name.isascii() and re.search(r"[A-Za-z]", name) and name.lower() != "none"
    return name if usable else ""
