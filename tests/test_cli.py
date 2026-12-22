from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import AsyncMock, patch

from PIL import Image
from refine_prompt.cli import main


class CliTests(unittest.TestCase):
    def test_preset_and_model_override_are_independent(self):
        config = Path(__file__).resolve().parents[1] / ".config/refine-prompt/settings.ini"
        argv = ["refine-prompt", "--config", str(config), "--image", "ref.png", "--prompt", "tram",
                "--preset", "fast", "--model", "moody_moss_int8"]
        with patch("sys.argv", argv), patch("refine_prompt.cli._run", AsyncMock()) as run:
            main()
        settings = run.await_args.args[2]
        self.assertEqual((settings.preset, settings.llm_model, settings.steps, settings.candidates),
                         ("moody_moss_int8", "qwen3-vl-8b-refine", 12, 2))

    def test_exact_baseline_stops_and_saves_report(self):
        with TemporaryDirectory() as folder:
            reference = Path(folder) / "reference.png"
            output = Path(folder) / "result.png"
            image = Image.new("RGB", (32, 32), "white")
            image.save(reference)
            argv = ["refine-prompt", "--image", str(reference), "--output", str(output),
                    "--prompt", "white", "--width", "32", "--height", "32", "--target-score", "100",
                    "--depth-weight", "0", "--semantic-weight", "0"]
            with (
                patch("sys.argv", argv), redirect_stdout(StringIO()) as stdout,
                redirect_stderr(StringIO()) as stderr,
                patch("refine_prompt.backends.Hub.render", AsyncMock(return_value=image)),
                patch("refine_prompt.backends.Hub.visual_feedback",
                      AsyncMock(return_value="The scene matches the reference.")),
                patch("refine_prompt.backends.Hub.variations", AsyncMock()) as vary,
            ):
                main()
            vary.assert_not_awaited()
            report = json.loads(stdout.getvalue())
            self.assertEqual(report["best"]["error"], 0)
            self.assertIn("[visual] white: The scene matches", stderr.getvalue())
            self.assertIn("baseline.png", stderr.getvalue())
            self.assertEqual((Path(report["directory"]) / "baseline.txt").read_text(), "white")
            with Image.open(output) as saved:
                saved.verify()
