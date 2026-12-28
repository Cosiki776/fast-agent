import unittest

from queue_app import LeaseQueue, ManualClock


class PublicContract(unittest.TestCase):
    def test_fifo(self) -> None:
        queue = LeaseQueue(ManualClock())
        queue.enqueue("a", {"value": 1})
        queue.enqueue("b", {"value": 2})
        self.assertEqual(queue.claim(10).job_id, "a")
