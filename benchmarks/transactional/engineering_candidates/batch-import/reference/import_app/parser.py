def parse(record):
    key = record["id"]
    amount = record["amount"]
    if not isinstance(key, str) or not key.strip():
        raise ValueError("invalid id")
    if isinstance(amount, bool) or not isinstance(amount, (int, str)):
        raise ValueError("invalid amount")
    amount = int(amount)
    if amount < 0:
        raise ValueError("negative amount")
    return {"id": key, "amount": amount}
