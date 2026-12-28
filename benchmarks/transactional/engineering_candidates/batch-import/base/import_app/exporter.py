import json


def export(rows):
    return json.dumps([{"id": key, "amount": value} for key, value in rows.items()])
