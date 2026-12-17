"""Dataset adapters return normalized metadata and original-pixel labels."""
import json
import hashlib
from pathlib import Path


def sha(data):
    return hashlib.sha256(data).hexdigest()


def dataset(name, annotations):
    path = Path(annotations)

    def items(p):
        return json.loads(p.read_bytes())

    def row(item, key, kind, coords):
        return dict(
            id=key,
            image=item.get("img_filename", item.get("image_path")),
            query=item["instruction"],
            kind=kind,
            coords=coords,
        )

    if name == "osworld-g":
        rows = [
            row(x, x["id"], x["box_type"], x["box_coordinates"]) for x in items(path)
        ]
    elif name == "v2":
        rows = []
        for part in ("desktop", "mobile", "web"):
            for x in items(path / f"screenspot_{part}_v2.json"):
                rows.append(row(x, f"v2_{len(rows):04}", "bbox", x["bbox"]))
    elif name == "pro956":
        table = {}
        for f in sorted(path.glob("*.json")):
            for x in items(f):
                key = sha(x["id"].encode())
                if key in table:
                    raise ValueError("Duplicate annotation ID")
                table[key] = row(x, x["id"], "xyxy", x["bbox"])
        keys = Path(__file__).with_name("pro956.txt").read_text().splitlines()
        rows = [table[k] for k in keys]
    else:
        raise ValueError(name)
    count = {"v2": 1272, "pro956": 956, "osworld-g": 564}[name]
    if len(rows) != count or len({x["id"] for x in rows}) != count:
        raise ValueError(f"Expected {count} distinct instructions by ID")
    return rows


def hit(point, size, kind, coords):
    """Mirror the benchmark point test, including horizontal ray crossings."""
    u, v = point
    if not (0 <= u <= 1 and 0 <= v <= 1):
        raise ValueError("Invalid click")
    x, y = u * size[0], v * size[1]
    if kind == "refusal":
        return False
    if kind in ("xyxy", "bbox"):
        a, b, c, d = coords
        if kind == "bbox":
            c, d = a + c, b + d
        return a <= x <= c and b <= y <= d
    if kind != "polygon" or len(coords) < 6 or len(coords) % 2:
        raise ValueError(kind)
    inside = False
    a, b = coords[-2:]
    for c, d in zip(coords[::2], coords[1::2]):
        if (d > y) != (b > y) and x < (a - c) * (y - d) / (b - d) + c:
            inside = not inside
        a, b = c, d
    return inside
