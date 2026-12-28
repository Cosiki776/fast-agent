import json


def export(rows):
    return json.dumps([{"id": key, "amount": rows[key]} for key in sorted(rows)])
