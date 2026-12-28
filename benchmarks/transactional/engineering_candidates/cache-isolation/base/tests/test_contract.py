import unittest

from cache_app.service import Service
from cache_app.store import Store


class Contract(unittest.TestCase):
    def test_update(self):
        store = Store({"updated": 1})
        a, b = Service(store), Service(store)
        self.assertEqual(a.read("updated"), 1)
        self.assertEqual(b.read("updated"), 1)
        a.update("updated", 2)
        self.assertEqual(a.read("updated"), 2)
        self.assertEqual(b.read("updated"), 2)
        store.update("updated", 3)
        self.assertEqual(a.read("updated"), 3)

    def test_isolation(self):
        a = Service(Store({"isolated": 1}))
        b = Service(Store({"isolated": 8}))
        self.assertEqual(a.read("isolated"), 1)
        self.assertEqual(b.read("isolated"), 8)

    def test_cache_hits(self):
        store = Store({"stable": 0, "other": 1})
        service = Service(store)
        for _ in range(20):
            self.assertEqual(service.read("stable"), 0)
        self.assertEqual(store.reads, 1)
        service.update("other", 2)
        self.assertEqual(service.read("stable"), 0)
        self.assertEqual(store.reads, 1)

    def test_missing_key(self):
        with self.assertRaises(KeyError):
            Service(Store({})).read("absent")
