"""Client configuration; model paths and GPU policy belong to the hub."""

from configparser import ConfigParser
from dataclasses import dataclass
import math
import os
from pathlib import Path
from urllib.parse import urlsplit


@dataclass(frozen=True)
class Settings:
    hub_url: str = "http://127.0.0.1:7870"
    timeout: float = 600
    preset: str = "earth_moss_int8"
    width: int = 1024
    height: int = 1024
    steps: int = 25
    cfg: float = 3
    sampler: str = "euler"
    negative_prompt: str = ""
    llm_model: str = "qwen4-35b-a3b-refine"
    temperature: float = 0.2
    max_tokens: int = 950
    llm_seed: int = 42
    seed: int = 731942
    rounds: int = 1
    candidates: int = 3
    detail_weight: float = 1
    depth_weight: float = 1
    semantic_weight: float = 1
    visual_weight: float = 1
    embedding_model: str = "qwen3-vl-embedding-2b"
    target_score: float | None = None
    output: Path = Path("refined.png")

    def __post_init__(self) -> None:
        url = urlsplit(self.hub_url)
        if url.scheme not in ("http", "https") or not url.hostname or url.query or url.fragment:
            raise ValueError("hub_url must be an HTTP(S) base URL")
        if not self.preset.strip() or not self.llm_model.strip():
            raise ValueError("MOSS and LLM presets must not be empty")
        if self.sampler not in ("euler", "dpmpp_2m"):
            raise ValueError("sampler must be euler or dpmpp_2m")
        for size in self.width, self.height:
            if size < 32 or size % 16:
                raise ValueError("width and height must be multiples of 16 and at least 32")
        for name in ("timeout", "steps", "rounds", "candidates", "max_tokens"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be positive")
        for value in self.cfg, self.temperature:
            if not math.isfinite(value) or value < 0:
                raise ValueError("cfg and temperature must be finite and nonnegative")
        if not 0 <= self.seed < 2**64 or not 0 <= self.llm_seed < 2**32:
            raise ValueError("expected unsigned 64-bit MOSS and 32-bit LLM seeds")
        if self.target_score is not None and not 0 <= self.target_score <= 100:
            raise ValueError("target_score must be between 0 and 100")
        if self.semantic_weight and not self.embedding_model.strip():
            raise ValueError("Semantic scoring requires an image embedding model")
        weights = self.detail_weight, self.depth_weight, self.semantic_weight, self.visual_weight
        if min(weights) < 0 or not 0 < sum(weights) < math.inf:
            raise ValueError("Scoring weights must be finite, nonnegative and not all zero")


def load_settings(path: Path | None = None, *, preset: str | None = None, **overrides) -> Settings:
    if path is None:
        relative = Path("refine-prompt/settings.ini")
        user = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config")) / relative
        checkout = Path(__file__).resolve().parents[2] / ".config" / relative
        path = next((p for p in (user, checkout) if p.is_file()), None)

    sections = {
        "moss": {"preset": str, "width": int, "height": int, "steps": int,
                 "cfg": float, "sampler": str, "negative_prompt": str},
        "llm": {"model": str, "temperature": float, "max_tokens": int, "seed": int},
        "runtime": {"hub_url": str, "timeout": float, "seed": int, "rounds": int,
                    "candidates": int, "target_score": float, "output": Path,
                    "detail_weight": float, "depth_weight": float, "semantic_weight": float,
                    "visual_weight": float, "embedding_model": str},
    }
    fields = {
        "sd_model": str, "llm_model": str, "llm_seed": int,
        **{k: v for k, v in sections["moss"].items() if k != "preset"},
        "temperature": float, "max_tokens": int, **sections["runtime"],
    }
    sections["general"] = {"default": str, "hub_url": str, "timeout": float}
    values = {}
    presets = {}
    if path is not None:
        ini = ConfigParser(interpolation=None)
        with path.expanduser().open(encoding="utf-8") as source:
            ini.read_file(source)
        for section in ini.sections():
            if section.startswith("preset:"):
                label = section.removeprefix("preset:")
                if not label or label != label.strip():
                    raise ValueError(f"Invalid preset name [{section}]")
                target = presets[label] = {}
                schema = fields
            elif section in sections:
                target = values
                schema = sections[section]
            else:
                raise ValueError(f"Unknown configuration section [{section}]")
            for key, raw in ini[section].items():
                if key not in schema:
                    raise ValueError(f"Unknown setting [{section}] {key}")
                name = f"llm_{key}" if section == "llm" and key in ("model", "seed") else key
                target["sd_model" if name == "preset" else name] = schema[key](raw)
    default = values.pop("default", None)
    selected = preset if preset is not None else default
    if selected is not None or presets:
        if selected not in presets:
            choices = ", ".join(presets) or "none configured"
            raise ValueError(f"Unknown refinement preset {selected!r}. Available: {choices}")
        values.update(presets[selected])
    if os.environ.get("AI_HUB_URL"):
        values["hub_url"] = os.environ["AI_HUB_URL"]
    if selected is None and os.environ.get("LLM_MODEL_NAME"):
        values["llm_model"] = os.environ["LLM_MODEL_NAME"]
    values.update(overrides)
    if "sd_model" in values:
        values["preset"] = values.pop("sd_model")
    return Settings(**values)
