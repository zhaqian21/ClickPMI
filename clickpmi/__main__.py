import argparse, json, time
from pathlib import Path
from .data import dataset, sha
from .policy import infer
from .backend import ACTORS, Backend
from .report import evaluate, write_csv


def dump(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(obj, allow_nan=False, ensure_ascii=False), encoding="utf8"
    )
    tmp.replace(path)


def predict(args, rows):
    from PIL import Image
    import torch

    out = args.out
    folder = out / "pred"
    folder.mkdir(exist_ok=True)
    signature = sha(
        json.dumps(
            [
                args.dataset,
                args.actor,
                args.counterfactual,
                args.offload,
                sha(Path(__file__).with_name("policy.py").read_bytes()),
                sha(Path(__file__).with_name("backend.py").read_bytes()),
                rows,
                str(args.weights.resolve()),
                str(args.repo.resolve()),
                torch.__version__,
            ],
            sort_keys=True,
        ).encode()
    )
    config = out / "run.json"
    if config.exists() and json.loads(config.read_bytes())["digest"] != signature:
        raise ValueError("Run configuration changed. Choose a new output directory.")
    dump(
        config,
        dict(
            dataset=args.dataset,
            actor=args.actor,
            offload=args.offload,
            digest=signature,
            labels=sha(json.dumps(rows, sort_keys=True).encode()),
        ),
    )
    model = None
    paths = []
    for i, row in enumerate(rows):
        path = folder / f"{i:04}.json"
        root = args.images.resolve()
        image_file = (root / row["image"]).resolve()
        if root not in image_file.parents:
            raise ValueError("Image outside dataset root")
        with Image.open(image_file) as f:
            image = f.convert("RGB")
        pixel = sha(str(image.size).encode() + image.tobytes())
        if path.exists():
            obj = json.loads(path.read_bytes())
            if (
                obj["pixel"] != pixel
                or obj["id"] != row["id"]
                or obj["run"] != signature
            ):
                raise ValueError(f"Cache mismatch for {path}")
        else:
            if model is None:
                model = Backend(args.repo, args.weights, args.actor, args.offload)
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            result = infer(image, row["query"], model, args.counterfactual)
            torch.cuda.synchronize()
            result.update(
                id=row["id"],
                pixel=pixel,
                size=image.size,
                seconds=time.perf_counter() - start,
                peak_bytes=torch.cuda.max_memory_allocated(),
                run=signature,
            )
            dump(path, result)
            print(i + 1, len(rows), row["id"], round(result["seconds"], 2), flush=True)
        paths.append(path)
    dump(out / "locked.json", {p.name: sha(p.read_bytes()) for p in paths})


def main():
    parser = argparse.ArgumentParser(description="Frozen GUI grounding experiments")
    parser.add_argument("command", choices=["run", "score"])
    parser.add_argument(
        "--dataset", choices=["pro956", "v2", "osworld-g"], required=True
    )
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--images", type=Path)
    parser.add_argument("--repo", type=Path, default=Path("GUI-Actor"))
    parser.add_argument("--weights", type=Path, default=Path("models"))
    parser.add_argument("--actor", choices=ACTORS, default=ACTORS[0])
    parser.add_argument(
        "--offload",
        action="store_true",
        help="Move verifier to CPU during Actor inference",
    )
    parser.add_argument("--counterfactual", action="store_true")
    parser.add_argument("--lambdas", type=float, nargs="+", default=[])
    args = parser.parse_args()
    if args.command == "run" and not args.images:
        parser.error("--images required for run")
    if args.command == "run" and args.lambdas and not args.counterfactual:
        parser.error("Use --counterfactual for a calibration sweep")
    rows = dataset(args.dataset, args.annotations)
    args.out.mkdir(exist_ok=True, parents=True)
    if args.command == "run":
        predict(args, rows)
    meta = json.loads((args.out / "run.json").read_bytes())
    if meta["labels"] != sha(json.dumps(rows, sort_keys=True).encode()):
        raise ValueError("Annotation mismatch")
    lock = json.loads((args.out / "locked.json").read_bytes())
    if len(lock) != len(rows):
        raise ValueError("Incomplete manifest")
    records = []
    for i in range(len(rows)):
        name = f"{i:04}.json"
        data = (args.out / "pred" / name).read_bytes()
        if sha(data) != lock[name]:
            raise ValueError(f"Prediction modified: {name}")
        records.append(json.loads(data))
    summary, decisions = evaluate(rows, records, args.lambdas)
    write_csv(args.out / "summary.csv", summary)
    write_csv(args.out / "decisions.csv", decisions)
    for r in summary:
        if r["group"] == "all" and r["reference"] == "base":
            print(r["method"], r["hits"], r["total"], round(r["accuracy_pct"], 3))


if __name__ == "__main__":
    main()
