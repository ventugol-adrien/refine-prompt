import json
from io import BytesIO
import unittest
from urllib.parse import parse_qs

import httpx
from PIL import Image

from refine_prompt import Refiner, Settings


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
    async def test_remote_loop_uses_winner_and_complete_rounds(self):
        s = Settings(width=32, height=32, candidates=2, rounds=3, target_score=100,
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
        self.assertEqual(progress[-1], "tie")

    async def test_invalid_batch_never_renders_candidates(self):
        def handler(request):
            if request.url.path == "/moss_int8_t2i":
                self.assertIn(b"prompt=initial&", request.content)
                return httpx.Response(200, content=png(render(0)))
            return variations(["duplicate", " duplicate "])

        with self.assertRaisesRegex(ValueError, "duplicate"):
            await Refiner(render(1), Settings(width=32, height=32, candidates=2)).run(
                "initial", transport=httpx.MockTransport(handler),
            )
