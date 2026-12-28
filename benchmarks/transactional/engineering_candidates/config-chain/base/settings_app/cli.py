import argparse
import json

from settings_app.config import resolve


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--enabled", choices=("true", "false"))
    parser.add_argument("--limit", type=int)
    args = parser.parse_args(argv)
    with open(args.config) as source:
        file_options = json.load(source)
    cli = {"enabled": bool(args.enabled) if args.enabled else None, "limit": args.limit}
    print(json.dumps(resolve(file_options, cli)))


if __name__ == "__main__":
    main()
