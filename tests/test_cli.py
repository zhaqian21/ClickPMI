import json
from pathlib import Path
import tempfile
from unittest import TestCase
from unittest.mock import patch, Mock
import sys
from clickpmi.__main__ import main


class TestCli(TestCase):
    def test_resume_and_lock(self):
        from PIL import Image

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "run"
            Image.new("RGB", (20, 20)).save(root / "dummy.png")
            rows = [
                dict(
                    id="0",
                    image="dummy.png",
                    query="test",
                    kind="bbox",
                    coords=[0, 0, 20, 20],
                )
            ]
            fake = Mock(__version__="test")
            fake.cuda.max_memory_allocated.return_value = 0
            args = [
                "clickpmi",
                "run",
                "--dataset",
                "v2",
                "--images",
                tmp,
                "--annotations",
                tmp,
                "--out",
                str(out),
            ]
            with patch.dict(sys.modules, {"torch": fake}), patch.object(
                sys, "argv", args
            ), patch("clickpmi.__main__.dataset", return_value=rows), patch(
                "clickpmi.__main__.Backend"
            ) as engine, patch(
                "builtins.print"
            ):
                engine.return_value.locate.return_value = ([0.5, 0.5], [(0.5, 0.5)])
                engine.return_value.score.return_value = 1.0
                main()
                main()
                self.assertEqual(engine.call_count, 1)
                self.assertIn("plus3", (out / "summary.csv").read_text())
                (out / "pred/0000.json").write_text("{}")
                args[1] = "score"
                with self.assertRaisesRegex(ValueError, "Prediction modified"):
                    main()
