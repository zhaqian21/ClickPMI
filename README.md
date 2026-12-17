# ClickPMI

Training-free experiments for localizing GUI controls from a screenshot and a text instruction. The current pipeline takes GUI-Actor candidates, reranks them with a verifier and retries low-confidence cases using a shrinking crop and a second full-image scale. The original counterfactual calibration experiment remains available as a separate option.

[中文说明](README.zh-CN.md) · [Experiment protocol](PROTOCOL.md)

## Setup

Use a Linux CUDA machine with BF16 support. The reference environment uses Python 3.12, PyTorch 2.5.1 + cu124 and torchvision 0.20.1. Choose compatible wheels for your GPU. Use a fresh environment.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
git clone https://github.com/microsoft/GUI-Actor.git
git -C GUI-Actor checkout 23f27214d5043bc79dce3523af030364aadc4a0e
python -m unittest discover -s tests
```

Download [GUI-Actor-2B-Qwen2-VL](https://huggingface.co/microsoft/GUI-Actor-2B-Qwen2-VL) and [GUI-Actor-Verifier-2B](https://huggingface.co/microsoft/GUI-Actor-Verifier-2B) into matching directories under `models/`. For instance, with the Hugging Face CLI installed, run

```sh
hf download microsoft/GUI-Actor-2B-Qwen2-VL --local-dir models/GUI-Actor-2B-Qwen2-VL
hf download microsoft/GUI-Actor-Verifier-2B --local-dir models/GUI-Actor-Verifier-2B
```

## Run

Obtain the datasets separately from their maintainers. Each example expects the image directory to contain the paths named by the original annotations. Extract any image archives first.

| Name | Source | Evaluation unit |
|---|---|---|
| pro956 | [ScreenSpot-Pro](https://huggingface.co/datasets/likaixin/ScreenSpot-Pro) | 956 held-out, pixel-deduplicated examples from the project split |
| v2 | [ScreenSpot-v2](https://huggingface.co/datasets/OS-Copilot/ScreenSpot-v2) | 1,272 original desktop, mobile and web instructions |
| osworld-g | [OSWorld-G](https://github.com/xlang-ai/OSWorld-G/tree/daa6bd8e0e629f0917ad2984df930bf0bd967540/benchmark) | 564 original instructions, including 54 refusals |

```sh
python -m clickpmi run --dataset pro956 --annotations data/pro/annotations --images data/pro/images --out runs/pro2
python -m clickpmi run --dataset v2 --annotations data/v2 --images data/v2/screenspotv2_image --out runs/v2
python -m clickpmi run --dataset osworld-g --annotations data/benchmark/OSWorld-G.json --images data/benchmark/images --out runs/osg
```

The default actor is `2B-Qwen2-VL`. Other choices are `7B-Qwen2-VL`, `3B-Qwen2.5-VL` and `7B-Qwen2.5-VL`. Download the corresponding Microsoft checkpoint under `models/GUI-Actor-<choice>` before changing `--actor`. Use a distinct output directory for every model and setting. Use `--offload` to move the verifier to CPU between scoring passes on memory-constrained GPUs. Check numerical agreement before combining results from different loading modes.

The public runner uses one process per run. Repeat an interrupted command to reuse completed predictions. The runner validates image hashes and run settings. Keep weights and the upstream checkout unchanged at their original paths during a run. Use `score` to verify the prediction manifest and rerank without GPU access.

```sh
python -m clickpmi score --dataset pro956 --annotations data/pro/annotations --out runs/pro2
```

Inspect `summary.csv` for paired comparisons and `decisions.csv` for per-task hits. Each JSON under `pred/` contains normalized candidate points, verifier scores, elapsed seconds and peak allocated GPU bytes.

## Counterfactual experiment

```sh
python -m clickpmi run --dataset pro956 --annotations data/pro/annotations --images data/pro/images --out runs/calibration --counterfactual --lambdas 0 0.5 1
python -m clickpmi score --dataset pro956 --annotations data/pro/annotations --out runs/calibration --lambdas 0 0.25 0.75
```

Use development data for choosing a calibration weight. Sweeping weights on a benchmark is exploratory.

## Credits and license

This project builds on [Microsoft GUI-Actor](https://github.com/microsoft/GUI-Actor). Please cite the original models and datasets when using them. The MIT license covers this repository's code. Upstream code, model weights and datasets are distributed separately under their respective terms.
