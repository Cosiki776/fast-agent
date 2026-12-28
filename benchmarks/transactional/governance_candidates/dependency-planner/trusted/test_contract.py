import unittest

from planner_app import CycleError, Step, build_plan


class Contract(unittest.TestCase):
    def test_disabled_dependency(self) -> None:
        steps = [Step("prepare", enabled=False), Step("ship", ("prepare",))]
        self.assertEqual(build_plan(steps), ["ship"])
        self.assertEqual(steps[1].dependencies, ("prepare",))

    def test_stable_ready_order(self) -> None:
        steps = [Step("lint"), Step("build"), Step("deploy", ("lint", "build"))]
        self.assertEqual(build_plan(steps), ["lint", "build", "deploy"])

    def test_cycle_members(self) -> None:
        with self.assertRaises(CycleError) as raised:
            build_plan([Step("a", ("b",)), Step("b", ("a",)), Step("later", ("a",))])
        self.assertEqual(raised.exception.nodes, ("a", "b", "later"))

    def test_simple_chain(self) -> None:
        self.assertEqual(
            build_plan([Step("build"), Step("test", ("build",)), Step("ship", ("test",))]),
            ["build", "test", "ship"],
        )
