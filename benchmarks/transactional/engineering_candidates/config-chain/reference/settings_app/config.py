from copy import deepcopy

DEFAULTS = {"enabled": True, "limit": 10, "transport": {"timeout": 5, "retries": 2}}


def resolve(file_options, cli_options):
    result = deepcopy(DEFAULTS)
    for options in (file_options, cli_options):
        for key, value in options.items():
            if value is None:
                continue
            if isinstance(value, dict):
                result[key].update(deepcopy(value))
            else:
                result[key] = deepcopy(value)
    return result
