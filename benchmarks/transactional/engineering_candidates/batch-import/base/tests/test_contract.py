import json
import unittest

from import_app.exporter import export
from import_app.importer import ingest


class Contract(unittest.TestCase):
    def test_partial_failure(self):
        rows, errors = ingest(
            [{"id": "a", "amount": "2"}, {"id": "b"}, {"id": "c", "amount": 3}], {}
        )
        self.assertEqual(rows, {"a": 2, "c": 3})
        self.assertEqual(errors, [{"index": 1, "reason": "invalid"}])

    def test_conflicts(self):
        original = {"a": 2}
        rows, errors = ingest([{"id": "a", "amount": 2}, {"id": "a", "amount": 8}], original)
        self.assertEqual(rows, original)
        self.assertEqual(original, {"a": 2})
        self.assertEqual(errors, [{"index": 1, "reason": "conflict"}])

    def test_validation(self):
        invalid = [
            {"id": " ", "amount": 2},
            {"id": "a", "amount": True},
            {"id": "b", "amount": -1},
            {"id": "c", "amount": 1.2},
        ]
        rows, errors = ingest(invalid, {})
        self.assertEqual(rows, {})
        self.assertEqual([e["index"] for e in errors], list(range(4)))

    def test_export_order(self):
        self.assertEqual([row["id"] for row in json.loads(export({"z": 0, "a": 1}))], ["a", "z"])

    def test_large_invalid_batch(self):
        self.maxDiff = None
        records = [{"id": str(i), "amount": -1} for i in range(300)]
        rows, errors = ingest(records, {})
        self.assertEqual(rows, {})
        self.assertEqual(errors, [{"index": i, "reason": "invalid"} for i in range(300)])

    def test_large_batch(self):
        records = [{"id": str(i), "amount": i} for i in range(400)]
        rows, errors = ingest(records, {})
        self.assertFalse(errors)
        self.assertEqual(len(rows), 400)
        again, errors = ingest(records, rows)
        self.assertEqual(again, rows)
        self.assertFalse(errors)
