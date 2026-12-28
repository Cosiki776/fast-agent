from import_app.parser import parse


def ingest(records, existing):
    rows = dict(existing)
    errors = []
    for index, record in enumerate(records):
        try:
            row = parse(record)
            rows[row["id"]] = row["amount"]
        except (KeyError, ValueError, TypeError):
            rows.clear()
            errors.append({"index": index, "reason": "invalid"})
    return rows, errors
