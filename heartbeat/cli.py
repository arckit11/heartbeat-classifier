"""The `heartbeat` command."""

import argparse
from collections.abc import Sequence
from pathlib import Path

from heartbeat.crossval import report as e3_report
from heartbeat.crossval import run_cross_validation
from heartbeat.data.download import download_database
from heartbeat.data.plot import plot_ds1_beats
from heartbeat.data.prepare import load_config, prepare
from heartbeat.experiments import write_reports
from heartbeat.final import load_final, predict_test_sets, save_predictions, train_final
from heartbeat.settings import load_settings

# Both stay out of Git.
MODELS = Path("data/models")
PREDICTIONS = Path("data/predictions")


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="heartbeat", description="Not a medical device.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("download", help="fetch the three databases from PhysioNet")
    commands.add_parser("prepare", help="clean the signals, count the beats and plot a sample")
    commands.add_parser("evaluate", help="score the saved final models and write the reports")
    train = commands.add_parser("train", help="cross-validate on DS1, or train the final models")
    train.add_argument("stage", choices=["cv", "final"], help="cv chooses the settings; then final")
    args = parser.parse_args(argv)

    config = load_config()
    if args.command == "download":
        for db in config.databases:
            records = download_database(db, config.raw_dir)
            print(f"{db}: {len(records)} records, checksums OK")
    elif args.command == "train" and args.stage == "cv":
        settings = load_settings()
        print(e3_report(run_cross_validation(config, settings), settings))
    elif args.command == "train":
        train_final(config, load_settings(), load_final(), MODELS)
    elif args.command == "evaluate":
        settings = load_settings()
        sets = predict_test_sets(config, settings, MODELS)
        save_predictions(sets, PREDICTIONS)
        write_reports(config, settings, load_final(), sets)
        print((config.report_dir.parent / "targets.md").read_text())
    else:
        report = prepare(config)
        for db, summary in report["databases"].items():
            print(f"{db}: {summary['beats_in_files']} beats, usable {summary['usable']}")
        for split, counts in report["splits"].items():
            print(f"  {split}: {counts}")
        print(f"plot: {plot_ds1_beats(config)}")


if __name__ == "__main__":
    main()
