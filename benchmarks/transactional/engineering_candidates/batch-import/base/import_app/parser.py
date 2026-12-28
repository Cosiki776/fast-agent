def parse(record):
    return {"id": str(record["id"]), "amount": int(record["amount"])}
