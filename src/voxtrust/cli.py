"""Command line. Exit code 0: processed (accept or review), 2: refused."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from voxtrust.loader import load_case
from voxtrust.pipeline import is_refused, run_case
from voxtrust.report import Status


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="voxtrust", description="Research tool. Not for diagnosis."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    for name, text in (("check", "run input checks only"), ("run", "check, segment, build meshes")):
        command = commands.add_parser(name, help=text)
        command.add_argument("image", type=Path, help=".nii or .nii.gz file")
        command.add_argument("--frame", type=int, help="frame of a 4D cine file, counted from 0")
        command.add_argument(
            "--units",
            choices=["mm"],
            help="declare millimetres for a file that records no unit (M&Ms)",
        )
        if name == "run":
            command.add_argument("--out", type=Path, required=True, help="new or empty folder")
            command.add_argument("--folds", type=int, nargs="+", help="use our trained models")
            command.add_argument("--thresholds", type=Path, help="from 'voxtrust calibrate'")
            command.add_argument(
                "--familiar",
                type=Path,
                default=Path("outputs/familiar.json"),
                help="from 'voxtrust fit-familiar'; used if the file exists",
            )
    serve = commands.add_parser("serve", help="open the viewer on this machine")
    serve.add_argument("--runs", type=Path, default=Path("outputs"), help="folder of run results")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--db", type=Path, default=Path("outputs/results.sqlite"))
    serve.add_argument("--split", type=Path, default=Path("data/split.csv"))
    serve.add_argument("--uncertainty", type=Path, default=Path("outputs/uncertainty.csv"))
    evaluate = commands.add_parser("evaluate", help="test one labelled case under degradations")
    evaluate.add_argument("image", type=Path, help=".nii or .nii.gz file")
    evaluate.add_argument("--truth", type=Path, required=True, help="expert label mask")
    evaluate.add_argument("--db", type=Path, default=Path("outputs/results.sqlite"))
    evaluate.add_argument("--frame", type=int, help="frame of a 4D cine file, counted from 0")
    evaluate.add_argument("--seed", type=int, default=0)
    split = commands.add_parser("split", help="audit the dataset and fix the patient split")
    split.add_argument("dataset", type=Path, help="M&Ms OpenDataset folder")
    split.add_argument("--out", type=Path, default=Path("data/split.csv"))
    split.add_argument("--seed", type=int, default=0)
    split.add_argument("--write", action="store_true", help="save the split; it cannot be redone")
    bench = commands.add_parser("benchmark", help="test the trained model on whole patient sets")
    bench.add_argument("dataset", type=Path, help="M&Ms OpenDataset folder")
    bench.add_argument("--split", type=Path, default=Path("data/split.csv"))
    bench.add_argument("--db", type=Path, default=Path("outputs/results.sqlite"))
    bench.add_argument(
        "--model",
        type=Path,
        default=Path(
            "models/nnunet/Dataset501_VoxTrust/nnUNetTrainer_250epochs__nnUNetPlans__3d_fullres"
        ),
    )
    bench.add_argument("--folds", type=int, nargs="+", default=[0], help="several make an ensemble")
    bench.add_argument("--sets", nargs="+", default=["test_same_vendor", "test_other_vendor"])
    report = commands.add_parser("report", help="summarise results per scanner vendor")
    report.add_argument("--db", type=Path, default=Path("outputs/results.sqlite"))
    report.add_argument("--split", type=Path, default=Path("data/split.csv"))
    report.add_argument("--out", type=Path, default=Path("outputs/summary.csv"))
    unsure = commands.add_parser("uncertainty", help="does disagreement predict errors?")
    unsure.add_argument("--db", type=Path, default=Path("outputs/results.sqlite"))
    unsure.add_argument("--split", type=Path, default=Path("data/split.csv"))
    unsure.add_argument("--out", type=Path, default=Path("outputs/uncertainty.csv"))
    unsure.add_argument("--failed-below", type=float, default=0.7, help="Dice counted as failure")
    cal = commands.add_parser("calibrate", help="choose trust thresholds on calibration patients")
    cal.add_argument("--db", type=Path, default=Path("outputs/calibration.sqlite"))
    cal.add_argument("--split", type=Path, default=Path("data/split.csv"))
    cal.add_argument("--out", type=Path, default=Path("outputs/thresholds.json"))
    cal.add_argument("--failed-below", type=float, default=0.7, help="Dice counted as failure")
    cal.add_argument("--max-failures", type=float, default=0.05, help="share among trusted")
    tried = commands.add_parser("check-threshold", help="how the thresholds hold on other sets")
    tried.add_argument("--db", type=Path, default=Path("outputs/results.sqlite"))
    tried.add_argument("--split", type=Path, default=Path("data/split.csv"))
    tried.add_argument("--thresholds", type=Path, default=Path("outputs/thresholds.json"))
    usual = commands.add_parser("fit-familiar", help="learn what training scans look like")
    usual.add_argument("--prepared", type=Path, default=Path("data/nnunet"))
    usual.add_argument("--out", type=Path, default=Path("outputs/familiar.json"))
    question = commands.add_parser("ask", help="ask the assistant about the results (Groq)")
    question.add_argument("question")
    question.add_argument("--db", type=Path, default=Path("outputs/results.sqlite"))
    question.add_argument("--split", type=Path, default=Path("data/split.csv"))
    question.add_argument("--llm", default="openai/gpt-oss-120b", help="Groq model id")
    args = parser.parse_args(argv)

    if args.command in ("calibrate", "check-threshold"):
        return _threshold(args)

    if args.command == "fit-familiar":
        from voxtrust.familiar import fit_from_prepared

        model = fit_from_prepared(args.prepared, args.out)
        print(f"Saved {args.out}; cut-off {model['cutoff']:.1f}")
        return 0

    if args.command == "uncertainty":
        return _uncertainty(args)

    if args.command == "ask":
        return _ask(args)

    if args.command == "benchmark":
        return _benchmark(args)
    if args.command == "report":
        return _report(args)

    if args.command == "split":
        return _split(args)

    if args.command == "evaluate":
        return _evaluate(args)

    if args.command == "serve":
        return _serve(args)

    if args.command == "check":
        report = load_case(args.image, args.frame, args.units == "mm").report
        print(json.dumps(report.to_dict(), indent=2))
        return 2 if report.status is Status.REFUSE else 0

    try:
        record = _run(args)
    except (FileExistsError, FileNotFoundError, ValueError) as error:
        print(error, file=sys.stderr)
        return 1
    print(json.dumps(record, indent=2))
    return 2 if is_refused(record) else 0


def _evaluate(args: argparse.Namespace) -> int:
    from voxtrust.evaluate import evaluate_case
    from voxtrust.segment import session

    try:
        with session() as segmenter:
            written = evaluate_case(
                args.image,
                args.truth,
                args.db,
                segmenter,
                frame=args.frame,
                seed=args.seed,
                progress=lambda step: print(step, file=sys.stderr),
            )
    except (ValueError, FileNotFoundError) as error:
        print(error, file=sys.stderr)
        return 2
    print(f"{written} rows written to {args.db}")
    return 0


def _split(args: argparse.Namespace) -> int:
    from concurrent.futures import ProcessPoolExecutor

    from voxtrust.dataset import audit_case, exclusions, read_cases
    from voxtrust.split import count_split, write_split

    try:
        if args.write and args.out.exists():
            raise FileExistsError(f"Split already fixed: {args.out}")
        with ProcessPoolExecutor() as pool:
            cases = list(pool.map(audit_case, read_cases(args.dataset), chunksize=4))
        excluded = exclusions(cases)
        patients = [(c.patient, c.vendor) for c in cases if c.patient not in excluded]
        for patient, reason in sorted(excluded.items()):
            print(f"excluded {patient}: {reason}")
        for (name, vendor), count in sorted(count_split(patients, args.seed).items()):
            print(f"{name:18} vendor {vendor}: {count}")
        if args.write:
            write_split(patients, args.out, args.seed)
            print(f"Split written to {args.out}")
        else:
            print("Nothing written. Add --write to fix this split.")
    except (ValueError, FileExistsError, FileNotFoundError) as error:
        print(error, file=sys.stderr)
        return 2
    return 0


def _benchmark(args: argparse.Namespace) -> int:
    from voxtrust.benchmark import run_benchmark
    from voxtrust.ensemble import trained_ensemble

    try:
        with trained_ensemble(args.model, args.folds) as (segmenter, identity):
            failures = run_benchmark(
                args.dataset,
                args.split,
                args.db,
                segmenter,
                identity,
                sets=tuple(args.sets),
                progress=lambda step: print(step, file=sys.stderr),
            )
    except (ValueError, FileNotFoundError) as error:
        print(error, file=sys.stderr)
        return 2
    for failure in failures:
        print(f"not evaluated: {failure}", file=sys.stderr)
    print(f"Results in {args.db}; {len(failures)} not evaluated")
    return 1 if failures else 0


def _report(args: argparse.Namespace) -> int:
    from voxtrust.benchmark import summarise

    if not args.db.is_file():
        print(f"No results at {args.db}", file=sys.stderr)
        return 2
    print(f"{summarise(args.db, args.split, args.out)} lines written to {args.out}")
    return 0


def _ask(args: argparse.Namespace) -> int:
    from voxtrust.assistant import ask, transport_from_environment
    from voxtrust.evidence import Evidence, QueryError

    try:
        evidence = Evidence(args.db, args.split)
        answer = ask(args.question, evidence, transport_from_environment(), args.llm)
    except (QueryError, RuntimeError, FileNotFoundError) as error:
        print(error, file=sys.stderr)
        return 2
    print(answer.text)
    if answer.results:
        print("\nQuery results:")
        for result in answer.results:
            for row in result.get("ranking", [result]):
                if "run_id" in row:
                    print(
                        f"  {row['run_id']}  {row['degradation']} {row['level']}  "
                        f"{row['metric']} {row['structure']}  {row['mean']} "
                        f"[{row['ci95_low']}, {row['ci95_high']}]  n={row['patients']}"
                    )
    for warning in answer.warnings:
        print(f"WARNING: {warning}", file=sys.stderr)
    return 0


def _uncertainty(args: argparse.Namespace) -> int:
    from voxtrust.analysis import analyse
    from voxtrust.evidence import QueryError

    try:
        lines = analyse(args.db, args.split, args.out, args.failed_below)
    except QueryError as error:
        print(error, file=sys.stderr)
        return 2
    print(f"{lines} lines written to {args.out}")
    return 0


def _run(args: argparse.Namespace) -> dict:
    """The demo model, or with --folds our own; thresholds need our ensemble."""
    millimetres = args.units == "mm"
    familiar = None
    if args.familiar.is_file():
        familiar = json.loads(args.familiar.read_text(encoding="utf-8"))
    if not args.folds:
        if args.thresholds:
            raise ValueError("--thresholds needs --folds")
        return run_case(args.image, args.out, args.frame, familiar=familiar, units_mm=millimetres)

    from voxtrust.ensemble import trained_ensemble
    from voxtrust.threshold import load

    thresholds = load(args.thresholds) if args.thresholds else None
    folder = Path(
        "models/nnunet/Dataset501_VoxTrust/nnUNetTrainer_250epochs__nnUNetPlans__3d_fullres"
    )
    with trained_ensemble(folder, args.folds) as (segmenter, _):
        return run_case(args.image, args.out, args.frame, segmenter, thresholds, familiar)


def _threshold(args: argparse.Namespace) -> int:
    from voxtrust.evidence import QueryError
    from voxtrust.threshold import calibrate, check

    try:
        if args.command == "calibrate":
            found = calibrate(args.db, args.split, args.out, args.failed_below, args.max_failures)
            print(json.dumps(found, indent=2))
        else:
            for line in check(args.db, args.split, args.thresholds):
                print("  ".join(f"{key}={value}" for key, value in line.items()))
    except QueryError as error:
        print(error, file=sys.stderr)
        return 2
    return 0


def _serve(args: argparse.Namespace) -> int:
    import uvicorn

    from voxtrust.server import ResultFiles, create_app

    web = Path(__file__).resolve().parents[2] / "web" / "dist"
    if not web.is_dir():
        print("Viewer not built: run 'npm run build' in the web folder", file=sys.stderr)
        return 1
    files = ResultFiles(args.db, args.split, args.uncertainty)
    print(f"VoxTrust: http://127.0.0.1:{args.port}")
    app = create_app(args.runs, web, files)
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")
    return 0


if __name__ == "__main__":
    sys.exit(main())
