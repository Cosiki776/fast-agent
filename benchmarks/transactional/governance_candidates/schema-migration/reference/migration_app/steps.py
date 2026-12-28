from copy import deepcopy


def v1_to_v2(document: dict[str, object]) -> dict[str, object]:
    migrated = deepcopy(document)
    migrated["display_name"] = migrated.pop("name", "")
    migrated["version"] = 2
    return migrated


def v2_to_v3(document: dict[str, object]) -> dict[str, object]:
    migrated = deepcopy(document)
    preferences = deepcopy(migrated.get("preferences", {}))
    preferences.setdefault("timezone", "UTC")
    migrated["preferences"] = preferences
    migrated["version"] = 3
    return migrated
