# refine-prompt

Python 3.12 library and thin CLI for a running AI Hub. MOSS renders and a
vision-capable LLM writes prompts and compares images on the server. Only
Pillow and `sd-instruments` process images locally. No local checkpoints,
Torch, ROCm, model unloading or daemon management are required.

```sh
uv sync --locked
export AI_HUB_URL=https://your-hub.example
uv run refine-prompt --image reference.png --prompt "A tram in Lisbon" \
  --rounds 1 --candidates 3 --output best.png > report.json
```

Use the base URL serving `POST /moss_int8_t2i` and `POST /v1/chat/completions`.
The latter must accept two inline images and JSON-schema responses. Depth
also requires `POST /depth_map` with `device=cpu` and `cpu_allow: [depth_map]`
in hub routing. Use `--depth-weight 0` on hubs without CPU depth. Use a
trusted endpoint: the reference, best render and prompt history are uploaded.

## Configuration

Edit [settings.ini](.config/refine-prompt/settings.ini) in the checkout, or
copy it to `~/.config/refine-prompt/settings.ini` (respects `XDG_CONFIG_HOME`)
for use outside the checkout. `--config PATH` selects a specific file.
User config takes precedence over checkout config.

`--preset` selects one complete run: `quality` (default, Qwen4), `balanced`
(Qwen3.5) or `fast` (Qwen3-VL). Copy a `[preset:name]` section to add a
combination and set `default` in `[general]` to change the default.

```sh
uv run refine-prompt --preset fast --image reference.png --prompt "A tram in Lisbon"
```

`sd_model` and `llm_model` name server presets, including their offloading
policies. For different CPU/GPU placement, select a server preset configured
for that placement. `seed` fixes the image noise; `llm_seed` controls prompt
generation. Increase `max_tokens` for larger candidate counts.

CLI overrides win, including `--model` for just the MOSS preset (formerly
also `--preset`) and `--llm-model` for just the refiner. `AI_HUB_URL` overrides
the INI URL. Legacy `[moss]`, `[llm]` and `[runtime]` settings still work as
defaults. `LLM_MODEL_NAME` only applies without a named preset.

Run `uv run refine-prompt --help` for overrides.

## Search and output

The reference is EXIF-oriented, center-cropped and resized to the configured
dimensions without stretching. Pre-crop it yourself for off-center subjects.
The baseline and all variations use the same MOSS seed. Each round sends
the reference first and current winner second, with the original prompt
and previous scores, in one request for distinct prompts. Candidate numbers
are only their positions in a batch; candidates are not paired by index across
rounds. `balanced` and `quality` include all prior prompts, scores and feedback.
`fast` keeps the winner's prompt and feedback but sends only scores for past
candidates. It asks for one focused correction and fresh descriptions for the
remaining slots, rotating the focus and LLM seed each round. If a batch repeats
the winner or copies a losing prompt or another candidate, it retries once
before rendering and fails if repetition persists. All prompts are saved before sequential rendering.
Ties keep the incumbent.

Ranking and `--target-score` use the weighted mean of three objective 0-100 contributions,
equally weighted by default. Higher is better. Stopping is checked after
the baseline and each complete round.

- `detail_score`: `100 / (1 + error)`, where `error` remains the mean relative
  difference in edge strength, Laplacian variance, fine variation and contrast.
- `depth_score`: 100 times one minus the capped reference-relative mean
  absolute depth error. The hub computes the reference map once per run
  and one map per render; `sd-instruments` compares them locally.
- `semantic_score`: raw cosine (-1 to 1) between normalized image embeddings,
  mapped to `50 * (1 + cosine)` only for ranking. The reference is embedded
  once. `embedding_model` must support multimodal `POST /v1/embeddings`
  with `input: [{content: [image_url part]}]`, e.g. Qwen3-VL-Embedding-2B
  with its projector and last-token pooling. No captions are generated.
  A single-model llama-server will switch between this model and the refiner.
- `visual_feedback`: the selected vision model's concise written comparison
  of the render and reference, with concrete discrepancies and corrections.
  It guides subsequent prompts and is included in reports; it is not a score.

Set `detail_weight`, `depth_weight`, and `semantic_weight` in a preset or use
the matching CLI flags. Weights must be nonnegative with at least one positive.
A zero weight skips that score's work and reports `null`. The textual visual
check still runs because its feedback guides subsequent prompts. Use
`--depth-weight 0 --semantic-weight 0` for detail-only ranking.

Progress goes to stderr. The CLI saves the winner and keeps the baseline and
all numbered prompt/image pairs in a unique sibling directory. Stdout is a
JSON report with metrics, error, score, round winners and paths.

## Library

```python
import asyncio
from PIL import Image
from refine_prompt import Refiner, load_settings


async def main():
    settings = load_settings(preset="fast", rounds=2, candidates=3)
    with Image.open("reference.png") as image:
        refiner = Refiner(image, settings)
    result = await refiner.run("A tram in Lisbon")
    result.best_image.save(settings.output)
    print(result.best.prompt, result.best.score)


asyncio.run(main())
```

Run offline tests with `uv run --locked python -m unittest discover -s tests`.
