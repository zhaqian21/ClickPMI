"""Thin adapter around a separately installed microsoft/GUI-Actor checkout."""
import math
import random
import sys
import tempfile
from pathlib import Path

ACTORS = ("2B-Qwen2-VL", "7B-Qwen2-VL", "3B-Qwen2.5-VL", "7B-Qwen2.5-VL")


class Backend:
    def __init__(self, repo, weights, actor, offload=False):
        import torch
        import numpy as np
        from transformers import AutoProcessor, Qwen2VLForConditionalGeneration

        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("A BF16-capable CUDA GPU is required")
        random.seed(20261217)
        np.random.seed(20261217)
        torch.manual_seed(20261217)
        torch.set_num_threads(4)
        sys.path[:0] = [str(repo / "src"), str(repo / "verifier")]
        if "2.5-VL" in actor:
            from gui_actor.modeling_qwen25vl import (
                Qwen2_5_VLForConditionalGenerationWithPointer as Actor,
            )
        else:
            from gui_actor.modeling import (
                Qwen2VLForConditionalGenerationWithPointer as Actor,
            )
        from gui_actor.inference import inference
        from verifier_model import (
            GroundingVerifier,
            grounding_system_message,
            draw_point_list,
        )

        self.inference = inference
        self.system = grounding_system_message
        self.mark = draw_point_list
        path = weights / ("GUI-Actor-" + actor)
        verifier = weights / "GUI-Actor-Verifier-2B"
        kwargs = dict(
            torch_dtype=torch.bfloat16,
            device_map="cuda:0",
            attn_implementation="sdpa",
            local_files_only=True,
        )
        self.processor = AutoProcessor.from_pretrained(
            path, use_fast=False, local_files_only=True
        )
        self.actor = Actor.from_pretrained(path, **kwargs).eval()
        # The upstream constructor expects a predictions file even in score-only mode.
        with tempfile.TemporaryDirectory() as folder:
            empty = Path(folder) / "empty.json"
            empty.write_text("[]")
            self.v = GroundingVerifier(json_prediction=str(empty))
        self.v.threshold = 0.95
        self.v.verifier_processor = AutoProcessor.from_pretrained(
            verifier, use_fast=False, local_files_only=True
        )
        tok = self.v.verifier_processor.tokenizer
        tok.pad_token = tok.eos_token
        labels = [tok.encode(t, add_special_tokens=False) for t in ("True", "False")]
        if any(len(x) != 1 for x in labels):
            raise ValueError(
                "The pinned verifier must have single-token True and False labels"
            )
        ids = [x[0] for x in labels]
        self.offload = offload
        if offload:
            kwargs["device_map"] = "cpu"
        self.v.verifier = Qwen2VLForConditionalGeneration.from_pretrained(
            verifier, **kwargs
        ).eval()

        def last(module, args):
            return (args[0][:, -1:, :],)

        def capture(module, args, output):
            self.logits = output.logits[0, -1, ids].float().tolist()

        self.actor.lm_head.register_forward_pre_hook(last)
        self.v.verifier.lm_head.register_forward_pre_hook(last)
        self.v.verifier.register_forward_hook(capture)
        self.torch = torch

    def locate(self, image, query):
        if self.offload:
            self.v.verifier.to("cpu")
            self.torch.cuda.empty_cache()
        msg = [
            dict(role="system", content=[dict(type="text", text=self.system)]),
            dict(
                role="user",
                content=[
                    dict(type="image", image=image),
                    dict(type="text", text=query),
                ],
            ),
        ]
        with self.torch.inference_mode():
            out = self.inference(
                msg,
                self.actor,
                self.processor.tokenizer,
                self.processor,
                use_placeholder=True,
                topk=5,
            )
        pts = self.v.get_prediction_region_point(
            out["attn_scores"],
            out["n_width"],
            out["n_height"],
            top_n=20,
            no_groups=True,
        )
        return (
            list(map(float, out["topk_points"][0])),
            [tuple(map(float, p)) for p in pts],
        )

    def score(self, image, point, query):
        if self.offload and self.v.verifier.device.type != "cuda":
            self.torch.cuda.empty_cache()
            self.v.verifier.to("cuda:0")
        x, y = point
        crop = self.mark(
            image.copy(), [[x * image.width, y * image.height]], crop_size=500
        )
        with self.torch.inference_mode():
            self.logits = None
            prob = self.v.verify(query, crop)
            t, f = self.logits
        s = t - f
        if not math.isfinite(s) or abs(prob - 1 / (1 + math.exp(-s))) >= 0.01:
            raise ValueError("Verifier score disagrees with the upstream probability")
        return s
