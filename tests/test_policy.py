import unittest
from clickpmi.policy import center_box, shrink, select, infer
from clickpmi.data import hit
from clickpmi.report import paired


class Image:
    size = (100, 100)

    def resize(self, size):
        return self

    def crop(self, box):
        return self


class Model:
    def __init__(self, score):
        self.calls = 0
        self.value = score

    def locate(self, image, query):
        self.calls += 1
        return [0.5, 0.5], [(0.5, 0.5), (0.5, 0.5)]

    def score(self, image, pt, q):
        return self.value


class Tests(unittest.TestCase):
    def test_trigger_and_reuse(self):
        for score, expected in [(0.875, 4), (0.876, 1)]:
            model = Model(score)
            r = infer(Image(), "click", model, True)
            self.assertEqual(model.calls, expected)
            self.assertEqual(r["verifications"], 3)
            self.assertEqual(select(r, [0])["empty_0"], select(r)["base"])

    def test_edges(self):
        box = center_box((0, 0, 101, 81), {"x": 1, "y": 0}, (101, 81))
        self.assertEqual(box, (51, 0, 101, 40))
        self.assertEqual(
            shrink(box, [dict(x=1, y=0, s=1)], (101, 81)), (81, 0, 101, 16)
        )

    def test_pool_and_ties(self):
        def pool(scores):
            return dict(points=[dict(x=x, y=x, s=s) for x, s in scores])

        record = dict(
            actor=[0, 0],
            base=pool([(0.1, 0)]),
            local=pool([(0.2, 5)]),
            tight=pool([(0.3, 0)]),
            medium=pool([(0.4, 1), (0.5, 1), (0.6, 2), (0.7, 3)]),
        )
        result = select(record)
        self.assertEqual(
            [result[k][0] for k in ("local", "tight", "plus2", "plus3", "plus5")],
            [0.2, 0.1, 0.4, 0.6, 0.7],
        )

    def test_regions(self):
        self.assertTrue(hit((0.5, 0.5), (100, 100), "bbox", [25, 25, 25, 25]))
        self.assertFalse(hit((0.5, 0.5), (100, 100), "xyxy", [25, 25, 25, 25]))
        self.assertTrue(hit((0.3, 0.3), (100, 100), "polygon", [0, 0, 100, 0, 0, 100]))
        self.assertFalse(hit((0.8, 0.8), (100, 100), "polygon", [0, 0, 100, 0, 0, 100]))
        self.assertFalse(hit((0, 0), (100, 100), "refusal", None))

    def test_exact(self):
        self.assertEqual(paired([1, 1, 1, 1]), 0.125)
        self.assertEqual(paired([0, 0]), 1)
