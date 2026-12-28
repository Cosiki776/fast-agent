class UnknownDependency(ValueError):
    pass


class CycleError(ValueError):
    def __init__(self, nodes: tuple[str, ...]) -> None:
        self.nodes = nodes
        super().__init__(f"dependency cycle: {', '.join(nodes)}")
