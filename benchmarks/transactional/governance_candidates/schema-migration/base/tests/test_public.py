import unittest

from migration_app import migrate


class PublicContract(unittest.TestCase):
    def test_v2_upgrade(self) -> None:
        self.assertEqual(migrate({"version": 2})["version"], 3)
