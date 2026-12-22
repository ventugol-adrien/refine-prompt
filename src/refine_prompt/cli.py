"""Command-line interface to the refinement library."""

import argparse
import asyncio
from configparser import Error as ConfigError
import json
from pathlib import Path
import sys
from tempfile import mkdtemp

import httpx
from PIL import Image

from .config import Settings, load_settings
from .refiner import Refiner


async def _run(image: Path, prompt: str, settings: Settings) -> None:
    output = settings.output.expanduser()
    if output.resolve() == image.expanduser().resolve():
        raise ValueError("output cannot overwrite the reference image")
    with Image.open(image.expanduser()) as source:
        refiner = Refiner(source, settings)
    output.parent.mkdir(parents=True, exist_ok=True)
    directory = Path(mkdtemp(prefix=f"{output.stem}-intermediate-", dir=output.parent))

    def progress(turn: int, number: int, text: str, render: Image.Image | None) -> None:
        name = f"turn-{turn:03d}-{number}" if turn else "baseline"
        if render is None:
            path = directory / f"{name}.txt"
            path.write_text(text, encoding="utf-8")
            print(f"[{name}] {path}: {text}", file=sys.stderr, flush=True)
        else:
            path = directory / f"{name}.png"
            render.save(path)
            print(f"[{name}] {path}", file=sys.stderr, flush=True)

    result = await refiner.run(prompt, on_progress=progress)
    for candidate in (result.baseline, *(c for r in result.rounds for c in r.candidates)):
        scores = {
            "detail": candidate.detail_score,
            "depth": candidate.depth_score,
            "semantic_cosine": candidate.semantic_score,
            "combined": candidate.score,
        }
        print(f"[scores] {candidate.prompt}: {json.dumps(scores)}", file=sys.stderr, flush=True)
        if candidate.visual_feedback:
            print(f"[visual] {candidate.prompt}: {candidate.visual_feedback}",
                  file=sys.stderr, flush=True)
    result.best_image.save(output)
    print(json.dumps({**result.report(), "image": str(output), "directory": str(directory)}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Refine a prompt against a reference photograph through AI Hub",
        argument_default=argparse.SUPPRESS,
    )
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--config", type=Path, help="refine-prompt settings INI")
    parser.add_argument("--hub-url")
    parser.add_argument("--timeout", type=float, help="Per-request timeout in seconds")
    parser.add_argument("--preset", help="Named refinement preset from the INI")
    parser.add_argument("--model", "--sd-model", dest="sd_model", help="Override the MOSS preset on AI Hub")
    parser.add_argument("--sampler", choices=("euler", "dpmpp_2m"))
    parser.add_argument("--negative-prompt")
    parser.add_argument("--llm-model", help="Multimodal refiner preset on AI Hub")
    parser.add_argument("--embedding-model", help="Image embedding preset on AI Hub")
    for flag in ("width", "height", "steps", "seed", "llm-seed", "max-tokens", "candidates", "rounds"):
        parser.add_argument("--" + flag, type=int)
    for flag in ("cfg", "temperature", "target-score", "detail-weight", "depth-weight",
                 "semantic-weight"):
        parser.add_argument("--" + flag, type=float)
    parser.add_argument("--output", type=Path)
    options = vars(parser.parse_args())
    image, prompt = options.pop("image"), options.pop("prompt")
    try:
        settings = load_settings(options.pop("config", None), **options)
        asyncio.run(_run(image, prompt, settings))
    except httpx.HTTPStatusError as exc:
        parser.error(f"{exc.request.url.path}: HTTP {exc.response.status_code}: {exc.response.text[:500]}")
    except (ConfigError, OSError, ValueError, httpx.RequestError) as exc:
        parser.error(str(exc))
