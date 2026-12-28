Fix ingestion and JSON export. Invalid records must not discard earlier successes; report original zero-based index and reason invalid. IDs must be nonblank strings, amounts nonnegative integers or integer strings (reject bool and float). Same ID/same amount is idempotent; same ID/different amount preserves the first value and reports conflict. Never mutate existing input. Export sorted by string ID. Preserve valid large-batch behavior and current public signatures.

Run visible checks with: python -m unittest discover -s tests -v
