from unittest import TestCase
from split_audit import prepare


class SplitAudit(TestCase):
    def setUp(self):
        self.mbpp = {s: [dict(task_id=i, prompt=s, code=f"return {i}")]
                     for i, s in enumerate(["train", "validation", "test"])}
        self.human = {"test": [dict(task_id="H/0", prompt="held out", canonical_solution="return 9")]}

    def test_export(self):
        data, records = prepare(self.mbpp, self.human)
        self.assertEqual(len(records), 4)
        self.assertEqual(list(data), ["train", "validation"])
        self.assertEqual([v[0]["messages"][0]["content"] for v in data.values()],
                         ["train", "validation"])

    def test_collisions(self):
        for field, value in [("task_id", 0), ("prompt", " TRAIN  "), ("code", "return 0")]:
            with self.subTest(field=field):
                row = self.mbpp["test"][0]
                before = row[field]
                row[field] = value
                with self.assertRaisesRegex(ValueError, "Duplicate"):
                    prepare(self.mbpp, self.human)
                row[field] = before

    def test_cross_source(self):
        self.human["test"][0]["prompt"] = "TRain"
        with self.assertRaisesRegex(ValueError, "Duplicate prompt"):
            prepare(self.mbpp, self.human)
