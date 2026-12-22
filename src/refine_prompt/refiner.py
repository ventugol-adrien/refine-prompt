"""Fixed-seed, detail-guided refinement against a reference image."""

from collections.abc import Callable
from dataclasses import asdict, astuple, dataclass
from statistics import mean

import httpx
from PIL import Image, ImageOps
from sd_instruments.image import DetailMetrics, DetailScorer

from .backends import Hub, image_part
from .config import Settings, load_settings

Progress = Callable[[int, int, str, Image.Image | None], None]


@dataclass(frozen=True)
class Candidate:
    prompt: str
    metrics: DetailMetrics
    error: float

    @property
    def score(self) -> float:
        return 100 / (1 + self.error)

    def report(self) -> dict:
        return {**asdict(self), "score": self.score}


@dataclass(frozen=True)
class Round:
    candidates: tuple[Candidate, ...]
    winner: Candidate


@dataclass(frozen=True)
class RefinementResult:
    reference: DetailMetrics
    baseline: Candidate
    best: Candidate
    best_image: Image.Image
    rounds: tuple[Round, ...]
    target_reached: bool

    def report(self) -> dict:
        return {
            "reference": asdict(self.reference),
            "baseline": self.baseline.report(),
            "best": self.best.report(),
            "rounds": [
                {"candidates": [c.report() for c in r.candidates], "winner": r.winner.report()}
                for r in self.rounds
            ],
            "target_reached": self.target_reached,
        }


def detail_error(reference: DetailMetrics, candidate: DetailMetrics) -> float:
    # sd-instruments 0.2.1 ships the scorer but predates DetailComparator.
    return mean(
        abs(value - base) / base if base else float(value != 0)
        for base, value in zip(astuple(reference), astuple(candidate), strict=True)
    )


class Refiner:
    def __init__(self, reference: Image.Image, settings: Settings | None = None):
        self.settings = settings or load_settings()
        size = self.settings.width, self.settings.height
        image = ImageOps.fit(ImageOps.exif_transpose(reference).convert("RGB"), size,
                             method=Image.Resampling.LANCZOS)
        self.reference = image_part(image)
        self.scorer = DetailScorer()
        self.metrics = self.scorer.score(image)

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

            async def evaluate(turn: int, number: int, text: str) -> tuple[Candidate, Image.Image]:
                image = await hub.render(text)
                if on_progress:
                    on_progress(turn, number, text, image)
                metrics = self.scorer.score(image)
                return Candidate(text, metrics, detail_error(self.metrics, metrics)), image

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
                    "reference_metrics": asdict(self.metrics),
                    "previous": [c.report() for c in history[-1].candidates] if history else [],
                })
                if on_progress:
                    for number, text in enumerate(prompts, 1):
                        on_progress(turn, number, text, None)
                candidates = []
                for number, text in enumerate(prompts, 1):
                    candidate, image = await evaluate(turn, number, text)
                    candidates.append(candidate)
                    if candidate.error < best.error:
                        best, best_image = candidate, image
                history.append(Round(tuple(candidates), best))

        return RefinementResult(self.metrics, baseline, best, best_image, tuple(history),
                                s.target_score is not None and best.score >= s.target_score)
