class Service:
    cache = {}  # noqa: RUF012 -- intentional faulty fixture: shared instance cache

    def __init__(self, store):
        self.store = store

    def read(self, key):
        if key not in self.cache:
            self.cache[key] = self.store.get(key)
        return self.cache[key]

    def update(self, key, value):
        self.store.update(key, value)
