# Don't Adapt Small Language Models for Tools; Adapt Tool Schemas to the Models

[![Paper](assets/badges/paper.svg)](https://aclanthology.org/2026.acl-long.948/)
[![arXiv](assets/badges/arxiv.svg)](https://arxiv.org/abs/2510.07248)
[![Project Page](assets/badges/project.svg)](https://holi-lab.github.io/PA-Tool/)
[![Poster](assets/badges/poster.svg)](https://holi-lab.github.io/PA-Tool/static/pdfs/poster.pdf)

**PA-Tool (Pretraining-Aligned Tool Schema Generation)** renames tools and their parameters to
names that a small language model already knows from pretraining. It needs no training.

<p align="center">
  <img src="assets/fig_main.png" width="100%" alt="PA-Tool generates candidate names, computes their peakedness, and selects an aligned tool schema.">
</p>

1. **Generate candidates.** The model proposes names for each tool or parameter description.
2. **Compute peakedness.** A candidate scores one point for every other candidate within a small edit distance.
3. **Select names.** The candidate with the highest peakedness becomes the new name. No two tools get the same name.

## Installation

Requires Python 3.11 or later.

```bash
pip install git+https://github.com/holi-lab/PA-Tool.git
```

## Usage

Start a [vLLM](https://docs.vllm.ai/) server with the model that will use the tools:

```bash
vllm serve Qwen/Qwen2.5-3B-Instruct --max-model-len 8192
```

Then rename the tools:

```python
from patool import align_tools

tools = [
    {"name": "WeatherAPI", "description": "Retrieves current weather conditions and forecasts for specified locations worldwide"},
    {"name": "FileManager", "description": "A tool that manages files and directories on the system, allowing users to create, delete, move, and organize files"},
]

aligned = align_tools(tools, model="Qwen/Qwen2.5-3B-Instruct")
for tool in aligned:
    print(tool["name"], "->", tool["aligned_name"])
```

Every item is returned with its new name as `aligned_name`, the `peakedness` of that name, and the `candidates` it was selected from.

A parameter is renamed in the same way. It also names the tool that it belongs to:

```python
parameters = [
    {
        "name": "location",
        "description": "Geographic location specified by city name or coordinates",
        "component_type": "parameter",
        "context": {"tool_name": "WeatherAPI", "tool_description": "Retrieves weather information for locations"},
    },
]

aligned = align_tools(parameters, model="Qwen/Qwen2.5-3B-Instruct")
```

More inputs are in [`examples/`](examples) ([tools](examples/tools.json), [parameters](examples/parameters.json)).

To use [OpenRouter](https://openrouter.ai/) instead of vLLM, set `OPENROUTER_API_KEY` and pass its address:

```python
aligned = align_tools(
    tools,
    model="meta-llama/llama-3.1-8b-instruct",
    base_url="https://openrouter.ai/api/v1",
)
```

### Settings

| Argument | Default | |
|---|---|---|
| `base_url` | `http://localhost:8000/v1` | Address of the server |
| `api_key` | `None` | Key of the server. By default it is read from `OPENROUTER_API_KEY` or `VLLM_API_KEY` |
| `n` | `32` | Number of candidate names per description |
| `temperature` | `0.4` | Temperature for sampling the candidates |
| `max_tokens` | `512` | Longest answer of the model |
| `seed` | `42` | Seed for sampling |
| `alpha` | `0.2` | Two names are similar if their edit distance is at most `alpha` × the longest candidate |
| `concurrency` | `32` | Requests sent at the same time |
| `disable_reasoning` | `True` | Ask reasoning models to answer without thinking |
| `top_p`, `top_k`, `repetition_penalty` | `1.0`, `0`, `1.0` | Sent with every request. `None` leaves a value to the server |

## Citation

```bibtex
@inproceedings{lee-etal-2026-dont,
    title = "Don{'}t Adapt Small Language Models for Tools; Adapt Tool Schemas to the Models",
    author = "Lee, Jonggeun  and
      Song, Woojung  and
      Han, Jongwook  and
      Pyun, Haesung  and
      Jo, Yohan",
    editor = "Liakata, Maria  and
      Moreira, Viviane P.  and
      Zhang, Jiajun  and
      Jurgens, David",
    booktitle = "Proceedings of the 64th Annual Meeting of the {A}ssociation for {C}omputational {L}inguistics (Volume 1: Long Papers)",
    month = jul,
    year = "2026",
    address = "San Diego, California, United States",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2026.acl-long.948/",
    doi = "10.18653/v1/2026.acl-long.948",
    pages = "20695--20719",
    ISBN = "979-8-89176-390-6"
}
```

## License

[Apache License 2.0](LICENSE)
