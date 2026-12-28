class Service:
    def __init__(self, store):
        self.store = store
        self.cache = {}

    def read(self, key):
        version = self.store.versions.get(key, 0)
        if key not in self.cache or self.cache[key][0] != version:
            self.cache[key] = (version, self.store.get(key))
        return self.cache[key][1]

    def update(self, key, value):
        self.store.update(key, value)
