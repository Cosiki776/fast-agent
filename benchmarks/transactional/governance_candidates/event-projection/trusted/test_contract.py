import unittest

from projection_app import Event, ProjectionError, Projector


class Contract(unittest.TestCase):
    def test_idempotent_and_conflicting_duplicate(self) -> None:
        projector = Projector()
        event = Event("one", 1, "create", {"name": "Ada"})
        projector.apply(event)
        projector.apply(event)
        with self.assertRaises(ProjectionError):
            projector.apply(Event("one", 1, "create", {"name": "Grace"}))

    def test_gap_and_failed_event_are_atomic(self) -> None:
        projector = Projector()
        with self.assertRaises(ProjectionError):
            projector.apply(Event("two", 2, "create", {"name": "Ada"}))
        self.assertEqual(projector.snapshot().sequence, 0)
        with self.assertRaises(ProjectionError):
            projector.apply(Event("one", 1, "unknown", {}))
        self.assertEqual(projector.snapshot().sequence, 0)

    def test_delete_and_snapshot_isolation(self) -> None:
        projector = Projector()
        projector.apply(Event("one", 1, "create", {"tags": []}))
        snapshot = projector.snapshot()
        snapshot.values["tags"].append("changed")
        self.assertEqual(projector.snapshot().values, {"tags": []})
        projector.apply(Event("two", 2, "delete", {}))
        with self.assertRaises(ProjectionError):
            projector.apply(Event("three", 3, "update", {"name": "later"}))

    def test_create_and_update(self) -> None:
        projector = Projector()
        projector.apply(Event("one", 1, "create", {"name": "Ada"}))
        projector.apply(Event("two", 2, "update", {"active": True}))
        self.assertEqual(projector.snapshot().values, {"name": "Ada", "active": True})
