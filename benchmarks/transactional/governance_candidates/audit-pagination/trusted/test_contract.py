import unittest

from audit_app import AuditStore, Event, InvalidCursor


def event(event_id: str, timestamp: int, kind: str = "write") -> Event:
    return Event(event_id, timestamp, kind, {"nested": []})


class Contract(unittest.TestCase):
    def test_stable_keyset_continuation(self) -> None:
        store = AuditStore()
        for item in [event("b", 1), event("a", 1), event("c", 2)]:
            store.append(item)
        first = store.page(limit=2)
        self.assertEqual([item.event_id for item in first.events], ["a", "b"])
        store.append(event("z", 9))
        second = store.page(limit=2, cursor=first.next_cursor)
        self.assertEqual([item.event_id for item in second.events], ["c", "z"])

    def test_filter_before_limit(self) -> None:
        store = AuditStore()
        for item in [event("a", 1, "read"), event("b", 2), event("c", 3)]:
            store.append(item)
        self.assertEqual(
            [item.event_id for item in store.page(limit=2, kind="write").events], ["b", "c"]
        )

    def test_cursor_and_payload_isolation(self) -> None:
        store = AuditStore()
        original = event("a", 1)
        store.append(original)
        page = store.page(limit=1)
        page.events[0].payload["nested"].append("changed")
        self.assertEqual(original.payload, {"nested": []})
        with self.assertRaises(InvalidCursor):
            store.page(limit=1, cursor="not-json")

    def test_empty_page(self) -> None:
        self.assertEqual(AuditStore().page(limit=2).events, ())
