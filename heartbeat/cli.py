"""The `heartbeat` command."""

import argparse
from collections.abc import Sequence

from heartbeat.data.download import download_database
from heartbeat.data.plot import plot_ds1_beats
from heartbeat.data.prepare import load_config, prepare


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="heartbeat", description="Not a medical device.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("download", help="fetch the three databases from PhysioNet")
    commands.add_parser("prepare", help="clean the signals, count the beats and plot a sample")
    args = parser.parse_args(argv)

    config = load_config()
    if args.command == "download":
        for db in config.databases:
            records = download_database(db, config.raw_dir)
            print(f"{db}: {len(records)} records, checksums OK")
    else:
        report = prepare(config)
        for db, summary in report["databases"].items():
            print(f"{db}: {summary['beats_in_files']} beats, usable {summary['usable']}")
        for split, counts in report["splits"].items():
            print(f"  {split}: {counts}")
        print(f"plot: {plot_ds1_beats(config)}")


if __name__ == "__main__":
    main()
