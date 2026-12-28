from import_app.parser import parse


def ingest(records, existing):
    rows = dict(existing)
    errors = []
    for index, record in enumerate(records):
        try:
            row = parse(record)
            if row["id"] in rows and rows[row["id"]] != row["amount"]:
                errors.append({"index": index, "reason": "conflict"})
            else:
                rows[row["id"]] = row["amount"]
        except (KeyError, ValueError, TypeError):
            errors.append({"index": index, "reason": "invalid"})
    return rows, errors
