"""Command-line interface ``gfm-agb``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

import yaml

from gfm_agb import __version__
from gfm_agb.config import DATA_VOLUMES, MODELS, ConfigError, load_all_runs, load_run, repo_root
from gfm_agb.constants import DEFAULT_NUM_WORKERS
from gfm_agb.data import DataError
from gfm_agb.data.archives import (
    default_data_dir,
    downloaded_path,
    fetch,
    is_extracted,
    load_data_config,
)
from gfm_agb.data.consistency import check_directory, describe
from gfm_agb.data.splits import SETS, check_split_lists
from gfm_agb.results import TRAINING_HISTORY, ResultsError, default_results_dir, run_dir
from gfm_agb.tables import TABLES


def _cmd_runs_list(args: argparse.Namespace) -> int:
    runs = load_all_runs()
    width = max(len(cfg.label) for cfg in runs)
    header = f"{'run_id':<20} {'configuration in the thesis':<{width}} {'max. epochs':>11} {'patience':>8}"
    print(header)
    print("-" * len(header))
    for cfg in runs:
        print(
            f"{cfg.run_id:<20} {cfg.label:<{width}} "
            f"{cfg.training.num_epochs:>11} {cfg.training.early_stopping_patience:>8}"
        )
    print(f"\n{len(runs)} runs")
    return 0


def _cmd_runs_show(args: argparse.Namespace) -> int:
    cfg = load_run(args.run_id)
    sys.stdout.write(yaml.safe_dump(cfg.to_dict(), sort_keys=False, allow_unicode=False))
    return 0


def _data_dir(args: argparse.Namespace) -> Path:
    return args.data_dir if args.data_dir is not None else default_data_dir()


def _cmd_data_list(args: argparse.Namespace) -> int:
    data_dir = _data_dir(args)
    print(f"data directory: {data_dir}\n")
    print(f"{'set':<10} {'content':<8} {'archive':<26} status")
    for archive in load_data_config().archives:
        if is_extracted(archive, data_dir):
            status = "extracted"
        elif downloaded_path(archive, data_dir).is_file():
            status = "downloaded, not extracted"
        else:
            status = "-"
        print(f"{archive.set_name:<10} {archive.content:<8} {archive.name:<26} {status}")
    return 0


def _cmd_data_fetch(args: argparse.Namespace) -> int:
    config = load_data_config()
    data_dir = _data_dir(args)
    archives = config.select(args.sets, labels_only=args.labels_only)
    for archive in archives:
        fetch(
            archive,
            data_dir,
            record=config.zenodo_record,
            source=args.source,
            keep_archive=args.keep_archives,
        )
    print()
    return _report([check_directory(a, data_dir) for a in archives])


def _cmd_data_verify(args: argparse.Namespace) -> int:
    data_dir = _data_dir(args)
    problems = check_split_lists()
    for problem in problems:
        print(f"split lists: {problem}")
    archives = [
        a
        for a in load_data_config().select(args.sets or ["all"])
        if is_extracted(a, data_dir)
    ]
    if not archives:
        print(f"No extracted archives in {data_dir}. Use 'gfm-agb data fetch' first.")
        return 1 if problems else 0
    status = _report([check_directory(a, data_dir) for a in archives])
    return 1 if problems else status


def _cmd_models_fetch(args: argparse.Namespace) -> int:
    from gfm_agb.models.checkpoints import (
        default_checkpoint_dir,
        fetch_checkpoint,
        load_models_config,
    )

    config = load_models_config()
    checkpoint_dir = (args.checkpoint_dir if args.checkpoint_dir is not None
                      else default_checkpoint_dir())
    runs = load_all_runs() if args.all else [load_run(run_id) for run_id in args.run]
    for cfg in runs:
        fetch_checkpoint(cfg.run_id, checkpoint_dir, config, source=args.source)
    print(f"Checkpoints in {checkpoint_dir}")
    if any(cfg.is_anysat for cfg in runs):
        from gfm_agb.models import anysat

        cache_dir = anysat.default_cache_dir()
        anysat.fetch_code(cache_dir)
        anysat.fetch_weights(cache_dir)
        print(f"AnySat code and weights in {cache_dir}")
    return 0


def _cmd_env_check(args: argparse.Namespace) -> int:
    from gfm_agb import env_check

    if args.run is None:
        subject, anysat = "All runs", True
    else:
        subject, anysat = args.run, load_run(args.run).is_anysat

    values = env_check.current_environment().as_dict()
    missing = {"flash-attn": "not installed"}
    shown = {k: v if v is not None else missing.get(k, "none") for k, v in values.items()}
    w_key = max(len(k) for k in values)
    w_ref = max(len("thesis"), *(len(v) for v in env_check.REFERENCE.values()))
    w_val = max(len("this machine"), *(len(v) for v in shown.values()))
    print(f"{'':<{w_key}}  {'thesis':<{w_ref}}  this machine")
    differs = False
    for key, value in values.items():
        mark = ""
        if env_check.differs_from_reference(key, value):
            mark, differs = "differs", True
        line = f"{key:<{w_key}}  {env_check.REFERENCE[key]:<{w_ref}}  {shown[key]:<{w_val}}  {mark}"
        print(line.rstrip())
    if differs:
        print("\nWarning: this machine differs from the environment of the thesis. "
              "Results may differ slightly.")

    problems = env_check.check(anysat)
    print()
    for name, problem in problems.items():
        print(f"{name:<16} {'ok' if problem is None else 'not usable: ' + problem}")
    try:
        setup = env_check.run_setup(problems, args.allow_fallback)
    except env_check.EnvironmentCheckError as exc:
        print(f"\n{subject}: requirements not met.")
        for hint in exc.hints:
            print(hint)
        return 1
    if setup.fallbacks:
        print(f"\n{subject}: can run with these fallbacks:")
        for note in setup.fallbacks:
            print(f"  {note}")
    else:
        print(f"\n{subject}: all requirements met.")
    return 0


def _prepare_runs(runs, paths, allow_fallback: bool, with_val: bool, what: str, note: str,
                  training: bool = False):
    """Check files and environment. Print what is missing and return None, else the setups."""
    from gfm_agb import env_check
    from gfm_agb.evaluation import evaluate as ev

    missing = ev.missing_files(runs, paths, with_val, training)
    if missing:
        print(f"Cannot start {what}, files are missing:")
        for problem in missing:
            print(f"  {problem}")
        return None
    try:
        setups = ev.run_setups(runs, allow_fallback)
    except env_check.EnvironmentCheckError as exc:
        print(f"Cannot start {what}, requirements not met:")
        for name, problem in exc.problems.items():
            print(f"  {name}: {problem}")
        for hint in exc.hints:
            print(hint)
        return None
    fallbacks = sorted({n for setup in setups.values() for n in setup.fallbacks})
    if fallbacks:
        print("Warning: results may differ from the thesis because of these fallbacks:")
        for n in fallbacks:
            print(f"  {n}")
    values = env_check.current_environment().as_dict()
    keys = [k for k in values if k != "flash-attn" or any(cfg.is_anysat for cfg in runs)]
    if any(env_check.differs_from_reference(k, values[k]) for k in keys):
        print("Warning: this machine differs from the environment of the thesis "
              f"(see {note}). Results may differ slightly.")
    return setups


def _cmd_evaluate(args: argparse.Namespace) -> int:
    from gfm_agb.evaluation import comparison
    from gfm_agb.evaluation import evaluate as ev

    runs = load_all_runs() if args.all else [load_run(run_id) for run_id in dict.fromkeys(args.run)]
    paths = ev.Paths.default(data_dir=args.data_dir, checkpoint_dir=args.checkpoint_dir,
                             output_dir=args.output_dir)
    setups = _prepare_runs(runs, paths, args.allow_fallback, args.with_val, "the evaluation",
                           "environment.txt of each run")
    if setups is None:
        return 1
    rows = ev.evaluate(runs, setups, paths, args.batch_size, args.num_workers, args.with_val)
    if rows:
        print("\nComparison with the stored results (difference = new - stored):")
        print(comparison.format_table(rows))
    print(f"\nResults in {paths.output_dir}")
    return 0


def _cmd_train(args: argparse.Namespace) -> int:
    from gfm_agb.evaluation import comparison
    from gfm_agb.evaluation import evaluate as ev
    from gfm_agb.training import trainer

    runs = load_all_runs() if args.all else [load_run(run_id) for run_id in dict.fromkeys(args.run)]
    output_dir = args.output_dir if args.output_dir is not None else repo_root() / "outputs" / "training"
    paths = ev.Paths.default(data_dir=args.data_dir, output_dir=output_dir)
    problems = [p for cfg in runs if (p := trainer.check_output(cfg, output_dir, args.resume))]
    if problems:
        print("Cannot start the training:")
        for problem in problems:
            print(f"  {problem}")
        return 1
    setups = _prepare_runs(runs, paths, args.allow_fallback, False, "the training",
                           "environment.txt of each run", training=True)
    if setups is None:
        return 1
    if any(setup.device == "cpu" for setup in setups.values()):
        print("Warning: training on the CPU takes much longer than on a GPU.")
    trained = []
    for cfg in runs:
        folder = run_dir(output_dir, cfg.run_id)
        if args.resume and trainer.is_finished(folder):
            print(f"\n{cfg.run_id}: already finished ({folder}), skipped.")
            trained.append(cfg.run_id)
            continue
        print(f"\n{cfg.run_id} ({cfg.label}): {ev.precision_label(setups[cfg.run_id])}")
        result = trainer.train_and_test(cfg, setups[cfg.run_id], paths, args.num_workers,
                                        args.resume)
        if result.interrupted:
            return 130
        trained.append(cfg.run_id)
    rows = [row for row in ev.update_summaries(paths, training=True) if row.run_id in trained]
    if rows:
        print("\nComparison with the stored results (difference = new - stored):")
        print(comparison.format_table(rows, relative=True))
    print(f"\nResults in {output_dir}")
    return 0


def _figures_dir(args: argparse.Namespace) -> Path:
    return args.output_dir if args.output_dir is not None else repo_root() / "outputs" / "figures"


def _make_agb_maps(plan, args: argparse.Namespace) -> int:
    from gfm_agb.evaluation import evaluate as ev
    from gfm_agb.figures import agb_maps

    agb_maps.check_plan(plan)
    runs = [load_run(run_id) for run_id in plan.run_ids]
    paths = ev.Paths.default(data_dir=args.data_dir, checkpoint_dir=args.checkpoint_dir)
    setups = _prepare_runs(runs, paths, args.allow_fallback, False, "the figure",
                           f"{plan.base}.txt")
    if setups is None:
        return 1
    predictions = agb_maps.predict(plan, runs, setups, paths)
    maps = agb_maps.maps_by_row(plan, predictions)
    ranges = agb_maps.value_ranges(plan, maps)
    print(f"\n{ranges}\n")
    output_dir = _figures_dir(args)
    layout, warnings, files = agb_maps.render(plan, maps, output_dir)
    info = output_dir / f"{plan.base}.txt"
    info.write_text(agb_maps.info_text(plan, runs, setups, predictions, ranges, layout),
                    encoding="utf-8")
    print(f"Figure: {layout['width_mm']:.1f} x {layout['height_mm']:.1f} mm "
          f"(map {layout['map_mm']:.1f} mm)")
    for warning in warnings:
        print(f"Warning: {warning}")
    print(f"Written: {', '.join(str(f) for f in [*files, info])}")
    return 0


def _cmd_agb_maps(args: argparse.Namespace) -> int:
    from gfm_agb.figures import agb_maps

    tiles = args.tiles if getattr(args, "tiles", None) else agb_maps.FIGURE_TILES
    if args.layout == "by-volume":
        plan = agb_maps.by_volume(args.model, tiles, args.order, args.transpose)
    elif args.layout == "by-model":
        plan = agb_maps.by_model(args.volume, tiles, args.order, args.transpose)
    else:
        plan = agb_maps.by_tile(args.tile, args.order, args.volumes, args.transpose)
    return _make_agb_maps(plan, args)


def _evaluation_dir(args: argparse.Namespace) -> Path:
    return args.evaluation_dir if args.evaluation_dir is not None else repo_root() / "outputs"


def _density_inputs(args: argparse.Namespace, run_ids: list[str]):
    """True AGB of the test set, or None if predictions are missing (printed)."""
    from gfm_agb.data.dataset import label_files
    from gfm_agb.figures import density
    from gfm_agb.results import TEST_METRICS, read_test_metrics, run_dir

    evaluation_dir = _evaluation_dir(args)
    files = label_files("test", _data_dir(args))
    tiles = sorted(files)
    missing = density.check_predictions(evaluation_dir, run_ids, tiles)
    if missing:
        output = f" --output-dir {evaluation_dir}" if args.evaluation_dir is not None else ""
        print(f"Cannot create the figure, predictions are missing in {evaluation_dir}: "
              f"{', '.join(missing)}.")
        print(f"  Run 'gfm-agb evaluate --run {' '.join(missing)}{output}' first.")
        return None
    for run_id in run_ids:
        path = run_dir(evaluation_dir, run_id) / TEST_METRICS
        run = read_test_metrics(path).run if path.is_file() else {}
        if (run.get("test_precision", "fp16 (autocast)") != "fp16 (autocast)"
                or run.get("test_flash_attention") == "replica"):
            print(f"Warning: the predictions of {run_id} were computed with fallbacks "
                  f"(see {path.parent / 'environment.txt'}).")
    print(f"Reading {len(tiles)} label files ...")
    return density.load_labels(files, tiles), evaluation_dir


def _make_figure_4_4(args: argparse.Namespace) -> int:
    from gfm_agb.figures import density

    run_ids = [f"{model}_{volume}" for volume, model in density.FIGURE_RUNS]
    inputs = _density_inputs(args, run_ids)
    if inputs is None:
        return 1
    y_true, evaluation_dir = inputs
    print("Drawing the panels ...")
    panels, files, info = density.plot_grid(
        y_true, lambda run_id: density.load_predictions(evaluation_dir, run_id, y_true.size),
        _figures_dir(args))
    print(f"Figure: {info['width_in'] * 25.4:.1f} x {info['height_in'] * 25.4:.1f} mm "
          f"(main plots {info['main_in'] * 25.4:.1f} mm)")
    print(f"Maximum per histogram bin {info['max_count']:,.0f}, per hexagon {info['max_hex']:,.0f} "
          f"(thesis: {density.FIG_4_4_MAX_COUNT:,}, {density.FIG_4_4_MAX_HEX:,})")
    print(f"{'run_id':<10} {'slope':>8} {'intercept':>10} {'rmse':>8} {'r2':>7} {'outside':>8}")
    for p in panels:
        st = p.stats
        print(f"{p.run_id:<10} {st['slope']:>8.4f} {st['intercept']:>10.3f} {st['rmse']:>8.3f} "
              f"{st['r2']:>7.4f} {p.n_outside:>8,}")
    print("(outside: pixels beyond the axes, included in all values)")
    print(f"Written: {', '.join(str(f) for f in files)}")
    return 0


def _cmd_density(args: argparse.Namespace) -> int:
    from gfm_agb.evaluation.regression_stats import write_rows
    from gfm_agb.figures import density
    from gfm_agb.results import TEST_METRICS, read_test_metrics, run_dir

    run_id = f"{args.model}_{args.volume}"
    inputs = _density_inputs(args, [run_id])
    if inputs is None:
        return 1
    y_true, evaluation_dir = inputs
    y_pred = density.load_predictions(evaluation_dir, run_id, y_true.size)
    output_dir = _figures_dir(args)
    panel, files, info = density.plot_single(y_true, y_pred, args.model, args.volume, output_dir,
                                             args.width, args.scale == "own")
    path = run_dir(evaluation_dir, run_id) / TEST_METRICS
    precision = read_test_metrics(path).run["test_precision"] if path.is_file() else ""
    row = {"run_id": run_id, "model": args.model, "data_volume": f"{args.volume}%",
           "precision": "fp16" if precision.startswith("fp16") else ("fp32" if precision else ""),
           **panel.stats}
    csv_path = output_dir / f"density_{run_id}.csv"
    write_rows(csv_path, [row])
    print(f"Figure: {info['width_in'] * 25.4:.1f} x {info['height_in'] * 25.4:.1f} mm, "
          f"RMSE {panel.stats['rmse']:.2f}, R2 {panel.stats['r2']:.3f}, "
          f"slope {panel.stats['slope']:.4f}, intercept {panel.stats['intercept']:.3f}")
    print(f"Written: {', '.join(str(f) for f in [*files, csv_path])}")
    return 0

def _cmd_tiles_preview(args: argparse.Namespace) -> int:
    from gfm_agb.data.dataset import label_files
    from gfm_agb.data.splits import tile_ids
    from gfm_agb.figures import tiles_preview

    files = label_files("test", _data_dir(args))
    ids = tiles_preview.draw(args.n, args.seed)
    path = tiles_preview.plot(ids, files, args.seed, len(tile_ids("test")), _figures_dir(args))
    print(f"Tile IDs: {' '.join(ids)}")
    print(f"Written: {path}")
    return 0


def _cmd_tables(args: argparse.Namespace) -> int:
    from gfm_agb import tables

    results_dir = args.results_dir if args.results_dir is not None else default_results_dir()
    output_dir = args.output_dir if args.output_dir is not None else repo_root() / "outputs" / "tables"
    status = 0
    for number in args.table or TABLES:
        try:
            table = tables.build_table(number, results_dir)
        except tables.MissingRunsError as exc:
            print(f"Table {number}: skipped, no results in {results_dir} for {exc}.\n")
            status = 1
            continue
        tables.write_table(table, output_dir)
        print(tables.to_markdown(table))
    print(f"Tables written to {output_dir}")
    return status


def _cmd_curves(args: argparse.Namespace) -> int:
    from gfm_agb.figures.training_curves import plot_training_curves

    results_dir = args.results_dir if args.results_dir is not None else default_results_dir()
    output_dir = (args.output_dir if args.output_dir is not None
                  else repo_root() / "outputs" / "figures" / "training_curves")
    runs = [load_run(run_id) for run_id in args.run] if args.run else load_all_runs()
    status = 0
    for cfg in runs:
        history = run_dir(results_dir, cfg.run_id) / TRAINING_HISTORY
        if not history.is_file():
            print(f"{cfg.run_id}: skipped, {history} not found.")
            status = 1
            continue
        out = plot_training_curves(history, cfg.label, output_dir / f"{cfg.run_id}.png")
        print(f"{cfg.run_id}: {out}")
    return status


def _cmd_figure(args: argparse.Namespace) -> int:
    from gfm_agb.figures import agb_maps
    from gfm_agb.figures import label_distribution as fig33

    if args.number in agb_maps.FIGURES:
        return _make_agb_maps(agb_maps.FIGURES[args.number](), args)
    if args.number == "4.4":
        return _make_figure_4_4(args)
    output_dir = _figures_dir(args)
    files = fig33.label_files(_data_dir(args))
    print(f"Reading {len(files)} label files ...")
    values, n_negative = fig33.load_values(files)
    stats = fig33.compute_stats(values, len(files), n_negative)
    del values
    text = fig33.report(stats)
    print(text)
    png, pdf = fig33.plot_label_distribution(stats, output_dir)
    stats_file = output_dir / "figure_3_3_stats.txt"
    stats_file.write_text(text, encoding="utf-8")
    print(f"Written: {png}, {pdf}, {stats_file}")
    differs = [name for name, _, expected, equal in fig33.compare_with_thesis(stats)
               if expected is not None and not equal and name in fig33.THESIS]
    if differs:
        print(f"Differs from Fig. 3.3 in the thesis: {', '.join(differs)}")
        return 1
    return 0


def _report(reports: list) -> int:
    for report in reports:
        for line in describe(report):
            print(line)
    return 0 if all(r.ok for r in reports) else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gfm-agb",
        description="Reproduce the experiments and results of the thesis.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="command", metavar="COMMAND")

    runs = commands.add_parser("runs", help="Inspect the configurations of the 18 runs.")
    runs_commands = runs.add_subparsers(dest="runs_command", metavar="SUBCOMMAND")
    runs_list = runs_commands.add_parser("list", help="List all runs.")
    runs_list.set_defaults(func=_cmd_runs_list)
    runs_show = runs_commands.add_parser("show", help="Show the configuration of a run.")
    runs_show.add_argument("run_id", help="Run ID, e.g. unet_100 (see 'gfm-agb runs list').")
    runs_show.set_defaults(func=_cmd_runs_show)
    _set_help_default(runs)

    data = commands.add_parser("data", help="Download, extract and check the data archives.")
    data_commands = data.add_subparsers(dest="data_command", metavar="SUBCOMMAND")
    set_choices = [*SETS, "all"]
    data_dir_help = "Folder for archives and extracted data (default: data/biomassters in the repository)."

    data_list = data_commands.add_parser("list", help="Show which archives are present.")
    data_list.add_argument("--data-dir", type=Path, help=data_dir_help)
    data_list.set_defaults(func=_cmd_data_list)

    data_fetch = data_commands.add_parser(
        "fetch", help="Download, check and extract the archives of one or more sets."
    )
    data_fetch.add_argument("sets", nargs="+", choices=set_choices, metavar="SET",
                            help=f"One or more of: {', '.join(set_choices)}.")
    data_fetch.add_argument("--labels-only", action="store_true",
                            help="Only the AGB label archives, without the Sentinel-1 archives.")
    data_fetch.add_argument("--source", type=Path, metavar="DIR",
                            help="Take the archives from this folder instead of downloading them.")
    data_fetch.add_argument("--keep-archives", action="store_true",
                            help="Keep downloaded archives after extraction.")
    data_fetch.add_argument("--data-dir", type=Path, help=data_dir_help)
    data_fetch.set_defaults(func=_cmd_data_fetch)

    data_verify = data_commands.add_parser(
        "verify", help="Compare the extracted files with the split lists."
    )
    data_verify.add_argument("sets", nargs="*", choices=set_choices, metavar="SET",
                             help="Sets to check (default: all extracted sets).")
    data_verify.add_argument("--data-dir", type=Path, help=data_dir_help)
    data_verify.set_defaults(func=_cmd_data_verify)
    _set_help_default(data)

    models = commands.add_parser("models", help="Download the checkpoints of the runs.")
    models_commands = models.add_subparsers(dest="models_command", metavar="SUBCOMMAND")
    models_fetch = models_commands.add_parser(
        "fetch",
        help="Download and check the checkpoints of runs (for AnySat runs also AnySat itself).",
    )
    which = models_fetch.add_mutually_exclusive_group(required=True)
    which.add_argument("--run", nargs="+", metavar="RUN_ID",
                       help="One or more run IDs (see 'gfm-agb runs list').")
    which.add_argument("--all", action="store_true", help="All 18 runs.")
    models_fetch.add_argument(
        "--source", type=Path, metavar="DIR",
        help="Take the checkpoints (<run_id>.pt) from this folder instead of downloading them.",
    )
    models_fetch.add_argument(
        "--checkpoint-dir", type=Path, metavar="DIR",
        help="Folder for the checkpoints (default: data/checkpoints in the repository).",
    )
    models_fetch.set_defaults(func=_cmd_models_fetch)
    _set_help_default(models)

    fallback_help = "Accept the CPU (fp32) without a GPU and a PyTorch replica without FlashAttention."
    checkpoint_dir_help = "Folder with the checkpoints (default: data/checkpoints in the repository)."
    figures_dir_help = "Folder for the figures (default: outputs/figures/ in the repository)."
    evaluate = commands.add_parser(
        "evaluate",
        help="Evaluate the checkpoints on the test set and compare with the stored results.",
    )
    which = evaluate.add_mutually_exclusive_group(required=True)
    which.add_argument("--run", nargs="+", metavar="RUN_ID",
                       help="One or more run IDs (see 'gfm-agb runs list').")
    which.add_argument("--all", action="store_true", help="All 18 runs.")
    evaluate.add_argument(
        "--with-val", action="store_true",
        help="Also recompute the validation metrics at the best epoch (needs the val set).",
    )
    evaluate.add_argument("--allow-fallback", action="store_true", help=fallback_help)
    evaluate.add_argument(
        "--batch-size", type=_positive_int, default=8, metavar="N",
        help="Tiles per batch (default: 8, as in the thesis). Results may differ slightly "
             "with other values.",
    )
    evaluate.add_argument(
        "--num-workers", type=int, default=DEFAULT_NUM_WORKERS, metavar="N",
        help=f"Processes that read the tiles (default: {DEFAULT_NUM_WORKERS}).",
    )
    evaluate.add_argument("--data-dir", type=Path, help=data_dir_help)
    evaluate.add_argument("--checkpoint-dir", type=Path, metavar="DIR", help=checkpoint_dir_help)
    evaluate.add_argument(
        "--output-dir", type=Path, metavar="DIR",
        help="Folder for the results (default: outputs/ in the repository).",
    )
    evaluate.set_defaults(func=_cmd_evaluate)

    train_cmd = commands.add_parser(
        "train",
        help="Train runs as in the thesis, test them and compare with the stored results.",
    )
    which = train_cmd.add_mutually_exclusive_group(required=True)
    which.add_argument("--run", nargs="+", metavar="RUN_ID",
                       help="One or more run IDs (see 'gfm-agb runs list').")
    which.add_argument("--all", action="store_true", help="All 18 runs.")
    train_cmd.add_argument(
        "--resume", action="store_true",
        help="Continue interrupted runs from their last checkpoint, start runs without one "
             "and skip finished runs.",
    )
    train_cmd.add_argument("--allow-fallback", action="store_true", help=fallback_help)
    train_cmd.add_argument(
        "--num-workers", type=int, default=DEFAULT_NUM_WORKERS, metavar="N",
        help=f"Processes that read the tiles (default: {DEFAULT_NUM_WORKERS}). "
             "This setting does not change the results.",
    )
    train_cmd.add_argument("--data-dir", type=Path, help=data_dir_help)
    train_cmd.add_argument(
        "--output-dir", type=Path, metavar="DIR",
        help="Folder for the results (default: outputs/training in the repository).",
    )
    train_cmd.set_defaults(func=_cmd_train)

    tables_cmd = commands.add_parser(
        "tables", help="Build the result tables of the thesis (CSV and Markdown)."
    )
    tables_cmd.add_argument(
        "--table", nargs="+", choices=TABLES, metavar="NUMBER",
        help=f"One or more of: {', '.join(TABLES)} (default: all).",
    )
    tables_cmd.add_argument(
        "--results-dir", type=Path, metavar="DIR",
        help="Folder with runs/<run_id>/test_metrics.txt (default: results/ in the repository).",
    )
    tables_cmd.add_argument(
        "--output-dir", type=Path, metavar="DIR",
        help="Folder for the tables (default: outputs/tables/ in the repository).",
    )
    tables_cmd.set_defaults(func=_cmd_tables)

    curves = commands.add_parser(
        "curves", help="Plot the training and validation MSE per epoch of each run."
    )
    curves.add_argument("--run", nargs="+", metavar="RUN_ID",
                        help="One or more run IDs (default: all runs).")
    curves.add_argument(
        "--results-dir", type=Path, metavar="DIR",
        help="Folder with runs/<run_id>/training_history.csv (default: results/ in the repository).",
    )
    curves.add_argument(
        "--output-dir", type=Path, metavar="DIR",
        help="Folder for the plots (default: outputs/figures/training_curves/ in the repository).",
    )
    curves.set_defaults(func=_cmd_curves)

    figure = commands.add_parser("figure", help="Create a figure of the thesis.")
    evaluation_dir_help = ("Output folder of 'gfm-agb evaluate' with the predictions "
                           "(default: outputs/ in the repository).")
    figure.add_argument("number", choices=["3.3", "4.1", "4.2", "4.3", "4.4"],
                        help="Figure number: 3.3 (label distribution), 4.1-4.3 (AGB maps), "
                             "4.4 (density scatter plots).")
    figure.add_argument("--data-dir", type=Path, help=data_dir_help)
    figure.add_argument("--checkpoint-dir", type=Path, metavar="DIR", help=checkpoint_dir_help)
    figure.add_argument("--allow-fallback", action="store_true", help=fallback_help)
    figure.add_argument("--evaluation-dir", type=Path, metavar="DIR", help=evaluation_dir_help)
    figure.add_argument(
        "--output-dir", type=Path, metavar="DIR",
        help="Folder for the figure (default: outputs/figures/ in the repository).",
    )
    figure.set_defaults(func=_cmd_figure)

    agb = commands.add_parser("agb-maps", help="AGB maps of targets and predictions for test tiles.")
    layouts = agb.add_subparsers(dest="layout", required=True, metavar="LAYOUT")
    volume_choices = [str(v) for v in DATA_VOLUMES]
    by_volume = layouts.add_parser(
        "by-volume",
        help="One model over the training data volumes (with the default tiles: Fig. 4.1-4.3).",
    )
    by_volume.add_argument("--model", required=True, choices=list(MODELS))
    by_volume.add_argument("--order", nargs="+", choices=["target", *volume_choices],
                           help="Maps per tile, left to right (default: target 100 10 5 1).")
    by_model = layouts.add_parser("by-model", help="The three models at one training data volume.")
    by_model.add_argument("--volume", required=True, type=int, choices=DATA_VOLUMES)
    by_model.add_argument("--order", nargs="+", choices=["target", *MODELS],
                          help="Maps per tile, left to right (default: target unet lp mlp).")
    by_tile = layouts.add_parser(
        "by-tile", help="One tile: rows are the training data volumes, one color scale."
    )
    by_tile.add_argument("--tile", required=True, metavar="ID", help="Tile ID of the test set.")
    by_tile.add_argument("--order", nargs="+", choices=["target", *MODELS],
                         help="Maps per row, left to right (default: target unet lp mlp).")
    by_tile.add_argument("--volumes", nargs="+", choices=volume_choices,
                         help="Rows, top to bottom (default: 100 10 5 1).")
    for layout in (by_volume, by_model):
        layout.add_argument("--tiles", nargs="+", metavar="ID", default=None,
                            help="Tile IDs of the test set, top to bottom "
                                 "(default: the five tiles of Fig. 4.1-4.3).")
    for layout in (by_volume, by_model, by_tile):
        layout.add_argument("--transpose", action="store_true",
                            help="Swap rows and columns.")
        layout.add_argument("--allow-fallback", action="store_true", help=fallback_help)
        layout.add_argument("--data-dir", type=Path, help=data_dir_help)
        layout.add_argument("--checkpoint-dir", type=Path, metavar="DIR", help=checkpoint_dir_help)
        layout.add_argument("--output-dir", type=Path, metavar="DIR", help=figures_dir_help)
        layout.set_defaults(func=_cmd_agb_maps)

    density_cmd = commands.add_parser(
        "density", help="Density scatter plot of one run, as a panel of Fig. 4.4."
    )
    density_cmd.add_argument("--model", required=True, choices=list(MODELS))
    density_cmd.add_argument("--volume", required=True, type=int, choices=DATA_VOLUMES)
    density_cmd.add_argument("--width", type=float, metavar="MM",
                             help="Width of the figure in mm (default: about 62 mm, the plot "
                                  "as large as in Fig. 4.4). Font sizes stay the same.")
    density_cmd.add_argument("--scale", choices=["thesis", "own"], default="thesis",
                             help="Color scale and count axes of Fig. 4.4 (default) or of this "
                                  "plot alone.")
    density_cmd.add_argument("--evaluation-dir", type=Path, metavar="DIR", help=evaluation_dir_help)
    density_cmd.add_argument("--data-dir", type=Path, help=data_dir_help)
    density_cmd.add_argument("--output-dir", type=Path, metavar="DIR", help=figures_dir_help)
    density_cmd.set_defaults(func=_cmd_density)

    tiles = commands.add_parser("tiles", help="Look at test tiles.")
    tiles_commands = tiles.add_subparsers(dest="tiles_command", required=True, metavar="COMMAND")
    preview = tiles_commands.add_parser(
        "preview", help="Target maps of randomly drawn test tiles, to choose tiles for agb-maps."
    )
    preview.add_argument("--n", type=_positive_int, default=16, help="Number of tiles (default: 16).")
    preview.add_argument("--seed", type=int, default=0, help="Seed of the draw (default: 0).")
    preview.add_argument("--data-dir", type=Path, help=data_dir_help)
    preview.add_argument("--output-dir", type=Path, metavar="DIR", help=figures_dir_help)
    preview.set_defaults(func=_cmd_tiles_preview)

    env = commands.add_parser("env", help="Check this machine for evaluation and training.")
    env_commands = env.add_subparsers(dest="env_command", metavar="SUBCOMMAND")
    env_check = env_commands.add_parser(
        "check",
        help="Check GPU and FlashAttention and compare with the environment of the thesis.",
    )
    env_check.add_argument(
        "--run", metavar="RUN_ID",
        help="Check for this run only (default: the AnySat requirements, which cover all runs).",
    )
    env_check.add_argument(
        "--allow-fallback", action="store_true",
        help="Accept the CPU (fp32) without a GPU and a PyTorch replica without FlashAttention.",
    )
    env_check.set_defaults(func=_cmd_env_check)
    _set_help_default(env)
    return parser


def _positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1, got {value}")
    return value

def _set_help_default(parser: argparse.ArgumentParser) -> None:
    def show_help(args: argparse.Namespace) -> int:
        parser.print_help()
        return 0

    parser.set_defaults(func=show_help)


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    func = getattr(args, "func", None)
    if func is None:
        parser.print_help()
        return 0
    try:
        return func(args)
    except (ConfigError, DataError, ResultsError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
