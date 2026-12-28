import unittest

from projection_app import Event, Projector


class PublicContract(unittest.TestCase):
    def test_create_update(self) -> None:
        projector = Projector()
        projector.apply(Event("one", 1, "create", {"name": "Ada"}))
        projector.apply(Event("two", 2, "update", {"active": True}))
        self.assertEqual(projector.snapshot().values, {"name": "Ada", "active": True})
