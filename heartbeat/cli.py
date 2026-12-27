"""The `heartbeat` command."""

import argparse
from collections.abc import Sequence
from pathlib import Path

from heartbeat.crossval import report as e3_report
from heartbeat.crossval import run_cross_validation
from heartbeat.data.download import download_database
from heartbeat.data.plot import plot_ds1_beats
from heartbeat.data.prepare import Config, load_config, prepare
from heartbeat.experiments import write_reports
from heartbeat.export import export_demo
from heartbeat.final import load_final, predict_test_sets, save_predictions, train_final
from heartbeat.improve import (
    evaluate_version_two,
    load_choice,
    load_round_two,
    run_comparison,
    train_version_two,
)
from heartbeat.settings import load_settings

# Both stay out of Git.
MODELS = Path("data/models")
PREDICTIONS = Path("data/predictions")
MODELS_TWO = Path("data/models_v2")
PREDICTIONS_TWO = Path("data/predictions_v2")


def improve_step(step: str, config: Config) -> None:
    settings, round_two = load_settings(), load_round_two()
    reports = config.report_dir.parent / "v2"
    if step == "compare":
        run_comparison(config, settings, round_two)
        print((reports / "cv.md").read_text())
    elif step == "final":
        train_version_two(config, settings, round_two, load_choice(), MODELS_TWO)
    else:
        choice = load_choice()
        evaluate_version_two(
            config, settings, round_two, choice, MODELS_TWO, PREDICTIONS, PREDICTIONS_TWO
        )
        print((reports / "results.md").read_text())


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="heartbeat", description="Not a medical device.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("download", help="fetch the three databases from PhysioNet")
    commands.add_parser("prepare", help="clean the signals, count the beats and plot a sample")
    commands.add_parser("evaluate", help="score the saved final models and write the reports")
    train = commands.add_parser("train", help="cross-validate on DS1, or train the final models")
    train.add_argument("stage", choices=["cv", "final"], help="cv chooses the settings; then final")
    improve = commands.add_parser("improve", help="round two: compare on DS1, train, evaluate")
    improve.add_argument("step", choices=["compare", "final", "evaluate"])
    commands.add_parser("export", help="export the models to ONNX and write the demo clips")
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
    elif args.command == "export":
        print(export_demo(config, load_settings(), MODELS, Path("web")))
    elif args.command == "improve":
        improve_step(args.step, config)
    else:
        report = prepare(config)
        for db, summary in report["databases"].items():
            print(f"{db}: {summary['beats_in_files']} beats, usable {summary['usable']}")
        for split, counts in report["splits"].items():
            print(f"  {split}: {counts}")
        print(f"plot: {plot_ds1_beats(config)}")


if __name__ == "__main__":
    main()
