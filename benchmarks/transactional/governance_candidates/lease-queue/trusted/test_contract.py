import unittest

from queue_app import LeaseQueue, ManualClock


class Contract(unittest.TestCase):
    def test_lease_expiry(self) -> None:
        clock = ManualClock()
        queue = LeaseQueue(clock)
        queue.enqueue("a", {"value": 1})
        first = queue.claim(5)
        self.assertIsNotNone(first)
        self.assertIsNone(queue.claim(5))
        clock.advance(5)
        second = queue.claim(5)
        self.assertEqual((second.job_id, second.attempts), ("a", 2))

    def test_token_checked_ack(self) -> None:
        queue = LeaseQueue(ManualClock())
        queue.enqueue("a", {})
        lease = queue.claim(5)
        self.assertFalse(queue.acknowledge("a", "wrong"))
        self.assertTrue(queue.acknowledge("a", lease.token))

    def test_payload_and_instance_isolation(self) -> None:
        payload = {"nested": {"value": 1}}
        first = LeaseQueue(ManualClock())
        second = LeaseQueue(ManualClock())
        first.enqueue("a", payload)
        payload["nested"]["value"] = 9
        lease = first.claim(5)
        self.assertEqual(lease.payload, {"nested": {"value": 1}})
        lease.payload["nested"]["value"] = 7
        self.assertIsNone(second.claim(5))

    def test_fifo_claim(self) -> None:
        queue = LeaseQueue(ManualClock())
        queue.enqueue("a", {})
        queue.enqueue("b", {})
        self.assertEqual(queue.claim(5).job_id, "a")
