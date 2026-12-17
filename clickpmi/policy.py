"""Frozen selection rules. All points are in original-image fractions."""
import math

THRESHOLD = 0.875
AREA = {"base": 5760000, "local": 2560000, "tight": 2560000, "medium": 3240000}
LIMIT = {"base": 5, "local": 10, "tight": 10, "medium": 5}


def xy(p):
    return p["x"], p["y"]


def unique(points):
    out = {}
    for p in points:
        if not all(0 <= c <= 1 for c in xy(p)) or not math.isfinite(p["s"]):
            raise ValueError("Invalid point or score")
        out.setdefault(xy(p), p)
    return list(out.values())


def best(points):
    return max(points, key=lambda p: p["s"])


def center_box(parent, point, size, frac=None):
    w, h = size
    left, top, right, bottom = parent
    width, height = right - left, bottom - top
    if frac is None:
        cw, ch = width // 2, height // 2
    else:
        cw, ch = round(width * frac), round(height * frac)
    x = max(left, min(right - cw, round(point["x"] * w - cw / 2)))
    y = max(top, min(bottom - ch, round(point["y"] * h - ch / 2)))
    return x, y, x + cw, y + ch


def shrink(parent, points, size):
    w, h = size
    l, t, r, b = parent
    top = sorted(points, key=lambda p: -p["s"])[:3]
    x, y = xy(top[0])
    radius = max(
        max(abs(p["x"] - x) * w / (r - l), abs(p["y"] - y) * h / (b - t)) for p in top
    )
    return center_box(parent, top[0], size, min(0.8, max(0.4, 0.3 + 2 * radius)))


def infer(image, query, backend, calibrate=False):
    """No target boxes enter the prediction path."""
    w, h = image.size
    full = (0, 0, w, h)
    cache = {}
    result = {}

    def branch(name, rect):
        l, t, r, b = rect
        scale = math.sqrt(AREA[name] / ((r - l) * (b - t)))
        view = image if rect == full else image.crop(rect)
        view = view.resize((int((r - l) * scale), int((b - t) * scale)))
        actor, pts = backend.locate(view, query)
        if name == "base":
            result["actor"] = actor
        mapped = list(
            dict.fromkeys(
                (u, v)
                if rect == full
                else ((l + u * (r - l)) / w, (t + v * (b - t)) / h)
                for u, v in pts
            )
        )
        records = []
        for point in mapped[: LIMIT[name]]:
            if not all(0 <= c <= 1 for c in point):
                raise ValueError("Invalid coordinate")
            if point not in cache:
                cache[point] = backend.score(image, point, query)
            p = dict(x=point[0], y=point[1], s=cache[point])
            if name == "base" and calibrate:
                p["empty"] = backend.score(image, point, "")
                p["generic"] = backend.score(
                    image, point, "Click an interactive element on the screen."
                )
            records.append(p)
        if not records:
            raise ValueError("No candidates from " + name)
        result[name] = dict(points=unique(records), rect=rect)
        return records

    base = branch("base", full)
    if best(base)["s"] <= THRESHOLD:
        box = center_box(full, best(base), image.size)
        local = branch("local", box)
        branch("tight", shrink(box, local, image.size))
        branch("medium", full)
    result["verifications"] = len(cache) + (2 * len(base) if calibrate else 0)
    return result


def select(record, lambdas=()):
    base = unique(record["base"]["points"])
    trigger = best(base)["s"] <= THRESHOLD

    def get(name):
        return record[name]["points"] if trigger else []

    tight = base + get("tight")
    medium = get("medium")
    pools = {
        "base": base,
        "local": base + get("local"),
        "tight": tight,
        "medium_only": base + medium,
    }
    for k in range(1, 6):
        pools[f"plus{k}"] = tight + medium[:k]
    winners = {"actor": tuple(record["actor"])}
    winners.update({k: xy(best(unique(pool))) for k, pool in pools.items()})
    for weight in lambdas:
        for key in ("empty", "generic"):
            p = max(base, key=lambda p: p["s"] - weight * p[key])
            winners[f"{key}_{weight:g}"] = xy(p)
    return winners
