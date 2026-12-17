import csv
from collections import Counter, defaultdict
from .data import hit
from .policy import select


def paired(groups):
    dist = Counter({0: 1})
    for v in groups:
        if not v:
            continue
        nxt = Counter()
        for k, n in dist.items():
            nxt[k + v] += n
            nxt[k - v] += n
        dist = nxt
    return sum(n for k, n in dist.items() if abs(k) >= abs(sum(groups))) / sum(
        dist.values()
    )


def evaluate(rows, records, lambdas=()):
    if len(rows) != len(records) or not rows:
        raise ValueError("Incomplete predictions")
    decisions = []
    for x, r in zip(rows, records):
        if x["id"] != r["id"]:
            raise ValueError("Wrong prediction order")
        clicks = select(r, lambdas)
        acc = {
            m: int(hit(pt, r["size"], x["kind"], x["coords"]))
            for m, pt in clicks.items()
        }
        decisions.append(dict(id=x["id"], pixel=r["pixel"], kind=x["kind"], **acc))
    summary = []
    groups = {"all": decisions}
    if any(x["kind"] == "refusal" for x in decisions):
        groups["click"] = [x for x in decisions if x["kind"] != "refusal"]
        for k in ["bbox", "polygon", "refusal"]:
            groups[k] = [x for x in decisions if x["kind"] == k]
    for group, a in groups.items():
        if not a:
            continue
        for m in clicks:
            for ref in ("base", "tight"):
                by_image = defaultdict(int)
                diffs = []
                for r in a:
                    d = r[m] - r[ref]
                    by_image[r["pixel"]] += d
                    diffs.append(d)
                n = sum(x[m] for x in a)
                summary.append(
                    dict(
                        group=group,
                        method=m,
                        reference=ref,
                        hits=n,
                        total=len(a),
                        accuracy_pct=100 * n / len(a),
                        gain=diffs.count(1),
                        loss=diffs.count(-1),
                        delta_pp=100 * sum(diffs) / len(a),
                        p=paired(list(by_image.values())),
                    )
                )
    return summary, decisions


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
