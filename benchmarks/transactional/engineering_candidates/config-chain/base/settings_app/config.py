DEFAULTS = {"enabled": True, "limit": 10, "transport": {"timeout": 5, "retries": 2}}


def resolve(file_options, cli_options):
    result = DEFAULTS.copy()
    for options in (file_options, cli_options):
        for key, value in options.items():
            if not value:
                continue
            if isinstance(value, dict):
                result[key].update(value)
            else:
                result[key] = value
    return result
