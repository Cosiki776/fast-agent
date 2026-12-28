import unittest

from audit_app import AuditStore


class PublicContract(unittest.TestCase):
    def test_empty(self) -> None:
        self.assertEqual(AuditStore().page(limit=2).events, ())
