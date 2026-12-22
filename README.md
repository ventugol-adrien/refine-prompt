# refine-prompt

Python 3.12 library and thin CLI for a running AI Hub. MOSS renders and a
vision-capable LLM writes prompts on the server. Only Pillow and the CPU
`sd-instruments` detail scorer process images locally. No local checkpoints,
Torch, ROCm, model unloading or daemon management are required.

```sh
uv sync --locked
export AI_HUB_URL=https://your-hub.example
uv run refine-prompt --image reference.png --prompt "A tram in Lisbon" \
  --rounds 1 --candidates 3 --output best.png > report.json
```

Use the base URL serving `POST /moss_int8_t2i` and `POST /v1/chat/completions`.
The latter must accept two inline images and JSON-schema responses. Use a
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
and previous scores, in one request for distinct prompts. All prompts are
saved before sequential rendering. Ties keep the incumbent.

Ranking uses mean absolute relative error across edge strength, Laplacian
variance, fine-scale variation and contrast. Zero reference values contribute
zero for a match and one otherwise. `score = 100 / (1 + error)`; higher is
better. This measures **detail, not semantic fidelity**. The previous
CLIP/depth thresholds are not comparable. `--target-score` stops after the
baseline or a complete round.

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
