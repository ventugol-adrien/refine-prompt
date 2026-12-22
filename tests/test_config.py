import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from refine_prompt import load_settings


class SettingsTests(unittest.TestCase):
    def test_whole_run_preset_and_overrides(self):
        with TemporaryDirectory() as directory, patch.dict(os.environ, {"LLM_MODEL_NAME": "other"}):
            path = Path(directory) / "settings.ini"
            path.write_text(
                "[general]\ndefault=photo\n"
                "[preset:photo]\nsd_model=earth\nllm_model=qwen4\nseed=91\nrounds=3\n"
                "[preset:draft]\nsd_model=moody\nllm_model=vl\nllm_seed=7\nrounds=1\n"
            )
            photo = load_settings(path)
            self.assertEqual((photo.preset, photo.llm_model, photo.seed, photo.rounds),
                             ("earth", "qwen4", 91, 3))
            draft = load_settings(path, preset="draft", rounds=2)
            self.assertEqual((draft.preset, draft.llm_model, draft.llm_seed, draft.rounds),
                             ("moody", "vl", 7, 2))
            self.assertNotEqual(draft.seed, photo.seed)
            with self.assertRaisesRegex(ValueError, "Unknown refinement preset"):
                load_settings(path, preset="missing")

    def test_precedence_and_distinct_seeds(self):
        with TemporaryDirectory() as directory, patch.dict(os.environ, {"AI_HUB_URL": "https://hub"}):
            path = Path(directory) / "settings.ini"
            path.write_text("[runtime]\nseed=9\nhub_url=http://localhost\n[llm]\nseed=21\n"
                            "[moss]\nsteps=12\nnegative_prompt=100% noise\n")
            settings = load_settings(path, steps=25)
            self.assertEqual((settings.seed, settings.llm_seed), (9, 21))
            self.assertEqual(settings.steps, 25)
            self.assertEqual(settings.hub_url, "https://hub")
            self.assertEqual(settings.negative_prompt, "100% noise")
            with self.assertRaisesRegex(ValueError, "candidates"):
                load_settings(path, candidates=0)
            path.write_text("[runtime]\nround=2\n")
            with self.assertRaisesRegex(ValueError, "Unknown setting"):
                load_settings(path)
