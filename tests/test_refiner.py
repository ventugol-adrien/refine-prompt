import json
from io import BytesIO
import unittest
from pathlib import Path
from urllib.parse import parse_qs

import httpx
from PIL import Image

from refine_prompt import Refiner, Settings, load_settings


def render(detail):
    image = Image.new("RGB", (32, 32))
    image.putpixel((10, 10), (detail,) * 3)
    return image


def png(image):
    data = BytesIO()
    image.save(data, "PNG")
    return data.getvalue()


def variations(prompts):
    return httpx.Response(200, json={"choices": [{
        "finish_reason": "stop", "message": {"content": json.dumps({"prompts": prompts})},
    }]})


class RefinerTests(unittest.IsolatedAsyncioTestCase):
    async def test_fast_retries_recycled_loser_before_rendering(self):
        config = Path(__file__).resolve().parents[1] / ".config/refine-prompt/settings.ini"
        settings = load_settings(config, preset="fast", width=32, height=32, rounds=2,
                                 depth_weight=0, semantic_weight=0)
        loser = "A vintage yellow and white Lisbon tram navigating a steep tree-lined street"
        copied = loser + ", with a red car and a black taxi nearby"
        batches = iter([[loser, "street scene"], [copied, "overhead wires"],
                        ["passengers beside the tracks", "close crop of the front window"]])
        seeds, rendered = [], []

        def handler(request):
            if request.url.path == "/moss_int8_t2i":
                form = parse_qs(request.content.decode())
                self.assertEqual(form["seed"], [str(settings.seed)])
                rendered.append(form["prompt"][0])
                return httpx.Response(200, content=png(render(100 if len(rendered) == 1 else 10)))
            body = json.loads(request.content)
            if body["response_format"]["json_schema"]["name"] == "visual":
                return httpx.Response(200, json={"choices": [{
                    "finish_reason": "stop", "message": {"content": '{"feedback":"Too wide."}'},
                }]})
            seeds.append(body["seed"])
            text = body["messages"][0]["content"][-1]["text"]
            self.assertNotIn(loser, text)
            self.assertIn("Too wide.", text)
            return variations(next(batches))

        result = await Refiner(render(100), settings).run("tram", transport=httpx.MockTransport(handler))
        self.assertEqual(result.best.prompt, "tram")
        self.assertEqual(len(set(seeds)), 3)
        self.assertEqual(len(rendered), 5)
        self.assertNotIn(copied, rendered)

    async def test_semantic_only_skips_other_scores_and_renormalizes(self):
        settings = Settings(width=32, height=32, detail_weight=0, depth_weight=0,
                            semantic_weight=2, target_score=50)
        vectors = iter([[1, 0], [0, 1]])

        def handler(request):
            if request.url.path == "/moss_int8_t2i":
                return httpx.Response(200, content=png(render(10)))
            if request.url.path == "/v1/chat/completions":
                return httpx.Response(200, json={"choices": [{
                    "finish_reason": "stop",
                    "message": {"content": json.dumps({"feedback": "The scene matches."})},
                }]})
            self.assertEqual(request.url.path, "/v1/embeddings")
            return httpx.Response(200, json={"data": [{"embedding": next(vectors)}]})

        result = await Refiner(render(100), settings).run("initial", transport=httpx.MockTransport(handler))
        self.assertIsNone(result.report()["reference"])
        for key in ("detail_score", "depth_score", "metrics"):
            self.assertIsNone(result.best.report()[key])
        self.assertEqual(result.best.visual_feedback, "The scene matches.")
        self.assertEqual(result.best.semantic_score, 0)
        self.assertEqual(result.best.score, 50)
        with self.assertRaisesRegex(ValueError, "weights"):
            Settings(detail_weight=0, depth_weight=0, semantic_weight=0)

    async def test_truncated_prompt_response_suggests_larger_budget(self):
        def handler(request):
            if request.url.path == "/moss_int8_t2i":
                return httpx.Response(200, content=png(render(10)))
            body = json.loads(request.content)
            if body["response_format"]["json_schema"]["name"] == "visual":
                return httpx.Response(200, json={"choices": [{
                    "finish_reason": "stop",
                    "message": {"content": json.dumps({"feedback": "Some details differ."})},
                }]})
            return httpx.Response(200, json={"choices": [{
                "finish_reason": "length", "message": {"content": '{"prompts": ['},
            }]})

        with self.assertRaisesRegex(ValueError, r"max_tokens=950.*--max-tokens 1900"):
            await Refiner(render(100), Settings(
                width=32, height=32, candidates=2, rounds=1, detail_weight=1,
                depth_weight=0, semantic_weight=0, max_tokens=950,
            )).run("tram", transport=httpx.MockTransport(handler))

    async def test_combined_score_changes_winner_and_reuses_reference_depth(self):
        depths = iter([100, 50, 100])
        visuals = iter(["The tram is too large.", "The tram is closer to reference size."])
        vectors = iter([[3, 0], [0, 4], [4, 3]])
        requests = []

        def handler(request):
            requests.append(request.url.path)
            if request.url.path == "/depth_map":
                self.assertIn(b'name="device"\r\n\r\ncpu', request.content)
                self.assertIn(b'name="image"; filename="input.png"', request.content)
                return httpx.Response(200, content=png(Image.new("L", (32, 32), next(depths))))
            if request.url.path == "/moss_int8_t2i":
                detail = 100 if b"prompt=initial&" in request.content else 90
                return httpx.Response(200, content=png(render(detail)))
            body = json.loads(request.content)
            if request.url.path == "/v1/embeddings":
                self.assertEqual(body["input"][0]["content"][0]["type"], "image_url")
                self.assertEqual(body["model"], settings.embedding_model)
                return httpx.Response(200, json={"data": [{"embedding": next(vectors)}]})
            content = body["messages"][0]["content"]
            if body["response_format"]["json_schema"]["name"] == "visual":
                self.assertEqual([p["type"] for p in content], ["image_url", "image_url", "text"])
                self.assertEqual(body["temperature"], 0)
                return httpx.Response(200, json={"choices": [{
                    "finish_reason": "stop",
                    "message": {"content": json.dumps({"feedback": next(visuals)})},
                }]})
            self.assertIn('"depth_score": 50', content[-1]["text"])
            self.assertIn("The tram is too large.", content[-1]["text"])
            self.assertIn("Avoid repeating", content[-1]["text"])
            return variations(["closer"])

        settings = Settings(width=32, height=32, candidates=1, rounds=2, target_score=85)
        result = await Refiner(render(100), settings).run("initial", transport=httpx.MockTransport(handler))
        self.assertEqual(requests.count("/depth_map"), 3)
        self.assertEqual(requests.count("/v1/embeddings"), 3)
        self.assertEqual(result.baseline.semantic_score, 0)
        self.assertEqual(result.baseline.visual_feedback, "The tram is too large.")
        self.assertAlmostEqual(result.baseline.score, (100 + 50 + 50) / 3)
        self.assertLess(result.best.detail_score, result.baseline.detail_score)
        self.assertEqual(result.best.prompt, "closer")
        self.assertAlmostEqual(result.best.semantic_score, 0.8)
        self.assertEqual(result.best.visual_feedback, "The tram is closer to reference size.")
        self.assertAlmostEqual(result.best.score, (result.best.detail_score + 100 + 90) / 3)
        self.assertTrue(result.target_reached)
        self.assertEqual(len(result.rounds), 1)

    async def test_remote_loop_uses_winner_and_complete_rounds(self):
        s = Settings(width=32, height=32, candidates=2, rounds=3, target_score=100,
                     depth_weight=0, semantic_weight=0,
                     seed=77, hub_url="https://example.test/api", sampler="dpmpp_2m")
        progress = []
        chats = []
        def handler(request):
            if request.url.path == "/api/moss_int8_t2i":
                form = parse_qs(request.content.decode())
                self.assertEqual(form["seed"], ["77"])
                self.assertEqual(form["sampler"], ["dpmpp_2m"])
                self.assertEqual(form["batch-size"], ["1"])
                prompt = form["prompt"][0]
                if prompt == "first":
                    self.assertEqual(progress[-2:], ["first", "second"])
                detail = {"initial": 10, "first": 80, "second": 30, "third": 100, "tie": 100}[prompt]
                return httpx.Response(200, content=png(render(detail)))
            self.assertEqual(request.url.path, "/api/v1/chat/completions")
            body = json.loads(request.content)
            self.assertTrue(body["cache_prompt"])
            if body["response_format"]["json_schema"]["name"] == "visual":
                return httpx.Response(200, json={"choices": [{
                    "finish_reason": "stop",
                    "message": {"content": json.dumps({"feedback": "Compared with reference."})},
                }]})
            chats.append(body["messages"][0]["content"])
            return variations(["first", "second"] if len(chats) == 1 else ["third", "tie"])

        result = await Refiner(render(100), s).run(
            "initial", transport=httpx.MockTransport(handler),
            on_progress=lambda turn, number, text, image: progress.append(text),
        )
        self.assertEqual([r.winner.prompt for r in result.rounds], ["first", "third"])
        self.assertTrue(result.target_reached)
        self.assertEqual(result.best.score, 100)
        self.assertEqual(chats[0][0], chats[1][0])
        self.assertNotEqual(chats[0][1], chats[1][1])
        self.assertIn("second", chats[1][2]["text"])
        self.assertIn("first", chats[1][2]["text"])
        self.assertIn("Compared with reference.", chats[1][2]["text"])
        self.assertIn("Avoid repeating", chats[1][2]["text"])
        self.assertEqual(progress[-1], "tie")

    async def test_invalid_batch_never_renders_candidates(self):
        def handler(request):
            if request.url.path == "/moss_int8_t2i":
                self.assertIn(b"prompt=initial&", request.content)
                return httpx.Response(200, content=png(render(0)))
            if request.url.path == "/v1/chat/completions":
                body = json.loads(request.content)
                if body["response_format"]["json_schema"]["name"] == "visual":
                    return httpx.Response(200, json={"choices": [{
                        "finish_reason": "stop",
                        "message": {"content": json.dumps({"feedback": "Compare the images."})},
                    }]})
            return variations(["duplicate", " duplicate "])

        with self.assertRaisesRegex(ValueError, "duplicate"):
            await Refiner(render(1), Settings(width=32, height=32, candidates=2,
                                             depth_weight=0, semantic_weight=0)).run(
                "initial", transport=httpx.MockTransport(handler),
            )
