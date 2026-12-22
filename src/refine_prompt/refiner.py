"""Fixed-seed refinement against reference detail, depth and semantics."""

from collections.abc import Callable
from dataclasses import asdict, dataclass
from math import sumprod

import httpx
from PIL import Image, ImageOps
from sd_instruments.image import DepthMapComparator, DetailComparator, DetailMetrics

from .backends import Hub, image_part
from .config import Settings, load_settings

Progress = Callable[[int, int, str, Image.Image | None], None]


@dataclass(frozen=True)
class Candidate:
    prompt: str
    metrics: DetailMetrics | None
    error: float | None
    detail_score: float | None
    depth_score: float | None
    semantic_score: float | None
    visual_score: int | None
    score: float

    def report(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class Round:
    candidates: tuple[Candidate, ...]
    winner: Candidate


@dataclass(frozen=True)
class RefinementResult:
    reference: DetailMetrics | None
    baseline: Candidate
    best: Candidate
    best_image: Image.Image
    rounds: tuple[Round, ...]
    target_reached: bool

    def report(self) -> dict:
        return {
            "reference": asdict(self.reference) if self.reference else None,
            "baseline": self.baseline.report(),
            "best": self.best.report(),
            "rounds": [
                {"candidates": [c.report() for c in r.candidates], "winner": r.winner.report()}
                for r in self.rounds
            ],
            "target_reached": self.target_reached,
        }


class Refiner:
    def __init__(self, reference: Image.Image, settings: Settings | None = None):
        self.settings = settings or load_settings()
        size = self.settings.width, self.settings.height
        image = ImageOps.fit(ImageOps.exif_transpose(reference).convert("RGB"), size,
                             method=Image.Resampling.LANCZOS)
        self.reference = image_part(image)
        self.reference_image = image
        self.detail = DetailComparator()
        self.metrics = self.detail.scorer.score(image) if self.settings.detail_weight else None

    async def run(
        self, prompt: str, *, on_progress: Progress | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> RefinementResult:
        if not prompt.strip():
            raise ValueError("prompt must not be empty")
        s = self.settings
        history: list[Round] = []
        async with httpx.AsyncClient(base_url=s.hub_url, timeout=s.timeout,
                                     transport=transport, trust_env=False) as client:
            hub = Hub(client, s)
            depth = DepthMapComparator()
            reference_depth = (depth.scorer.score(await hub.depth_map(self.reference_image))
                               if s.depth_weight else None)
            reference_embedding = await hub.image_embedding(self.reference) if s.semantic_weight else None
            total_weight = s.detail_weight + s.depth_weight + s.semantic_weight + s.visual_weight

            async def evaluate(turn: int, number: int, text: str) -> tuple[Candidate, Image.Image]:
                image = await hub.render(text)
                if on_progress:
                    on_progress(turn, number, text, image)
                weighted = 0.0
                metrics = error = detail_score = None
                if self.metrics is not None:
                    metrics = self.detail.scorer.score(image)
                    error = self.detail.distance(self.metrics, metrics)
                    detail_score = 100 / (1 + error)
                    weighted += s.detail_weight * detail_score
                depth_score = None
                if reference_depth is not None:
                    candidate_depth = depth.scorer.score(await hub.depth_map(image))
                    depth_score = 100 * (1 - depth.distance(reference_depth, candidate_depth))
                    weighted += s.depth_weight * depth_score
                semantic_score = None
                if reference_embedding is not None:
                    embedding = await hub.image_embedding(image_part(image))
                    cosine = sumprod(reference_embedding, embedding)
                    semantic_score = max(-1.0, min(1.0, cosine))
                    weighted += s.semantic_weight * (50 * (1 + semantic_score))
                visual_score = None
                if s.visual_weight:
                    visual_score = await hub.visual_score(self.reference, image)
                    weighted += s.visual_weight * visual_score
                return Candidate(text, metrics, error, detail_score, depth_score,
                                 semantic_score, visual_score, weighted / total_weight), image

            prompt = prompt.strip()
            if on_progress:
                on_progress(0, 0, prompt, None)
            baseline, best_image = await evaluate(0, 0, prompt)
            best = baseline
            for turn in range(1, s.rounds + 1):
                if s.target_score is not None and best.score >= s.target_score:
                    break
                prompts = await hub.variations(self.reference, best_image, {
                    "original": baseline.prompt,
                    "winner": best.report(),
                    "reference_metrics": asdict(self.metrics) if self.metrics else None,
                    "previous": [c.report() for c in history[-1].candidates] if history else [],
                })
                if on_progress:
                    for number, text in enumerate(prompts, 1):
                        on_progress(turn, number, text, None)
                candidates = []
                for number, text in enumerate(prompts, 1):
                    candidate, image = await evaluate(turn, number, text)
                    candidates.append(candidate)
                    if candidate.score > best.score:
                        best, best_image = candidate, image
                history.append(Round(tuple(candidates), best))

        return RefinementResult(self.metrics, baseline, best, best_image, tuple(history),
                                s.target_score is not None and best.score >= s.target_score)
