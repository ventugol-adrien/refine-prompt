"""Async AI Hub transport for the thin client."""

import base64
from io import BytesIO
import json

import httpx
from PIL import Image

from .config import Settings


def image_part(image: Image.Image) -> dict:
    data = BytesIO()
    image.save(data, format="PNG")
    encoded = base64.b64encode(data.getvalue()).decode("ascii")
    return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + encoded}}


class Hub:
    def __init__(self, client: httpx.AsyncClient, settings: Settings):
        self.client = client
        self.settings = settings

    async def render(self, prompt: str) -> Image.Image:
        s = self.settings
        response = await self.client.post("moss_int8_t2i", data={
            "preset": s.preset, "prompt": prompt, "negative-prompt": s.negative_prompt,
            "width": s.width, "height": s.height, "steps": s.steps, "cfg": s.cfg,
            "sampler": s.sampler, "seed": s.seed, "batch-size": 1,
        })
        response.raise_for_status()
        with Image.open(BytesIO(response.content)) as image:
            if image.size != (s.width, s.height):
                raise ValueError(f"Unexpected MOSS image size: {image.size}")
            return image.convert("RGB")

    async def variations(self, reference: dict, winner: Image.Image, context: dict) -> list[str]:
        s = self.settings
        instruction = (
            "Image 1 is the reference photograph. Image 2 is the current best render. "
            "Compare them silently. Write independent, standalone English text-to-image "
            "prompts to reproduce image 1. Preserve accurate details and correct discrepancies. "
            "The scores measure detail only, not semantic fidelity. "
            f"Return exactly {s.candidates} distinct prompts, about 120 words each, "
            'as JSON {"prompts": ["..."]}. Run history: ' + json.dumps(context)
        )
        schema = {
            "type": "object", "required": ["prompts"], "additionalProperties": False,
            "properties": {"prompts": {"type": "array", "items": {"type": "string"},
                                       "minItems": s.candidates, "maxItems": s.candidates}},
        }
        response = await self.client.post("v1/chat/completions", json={
            "model": s.llm_model, "temperature": s.temperature, "seed": s.llm_seed,
            "max_tokens": s.max_tokens, "cache_prompt": True,
            "response_format": {"type": "json_schema", "json_schema": {
                "name": "variations", "strict": True, "schema": schema,
            }},
            "messages": [{"role": "user", "content": [
                reference, image_part(winner), {"type": "text", "text": instruction},
            ]}],
        })
        response.raise_for_status()
        try:
            choice = response.json()["choices"][0]
            if choice["finish_reason"] != "stop":
                raise ValueError(f"LLM stopped early: {choice['finish_reason']}; check max_tokens")
            prompts = json.loads(choice["message"]["content"])["prompts"]
        except (KeyError, IndexError, TypeError, json.JSONDecodeError) as exc:
            raise ValueError("Invalid structured prompt response from AI Hub") from exc
        if not isinstance(prompts, list) or len(prompts) != s.candidates:
            raise ValueError(f"Expected exactly {s.candidates} candidate prompts")
        if any(not isinstance(p, str) or not p.strip() for p in prompts):
            raise ValueError("Expected nonempty prompt strings")
        prompts = [p.strip() for p in prompts]
        if len(set(prompts)) != len(prompts):
            raise ValueError("LLM returned duplicate prompts")
        return prompts
