class Store:
    def __init__(self, records):
        self.records = dict(records)
        self.reads = 0

    def get(self, key):
        self.reads += 1
        return self.records[key]

    def update(self, key, value):
        self.records[key] = value
