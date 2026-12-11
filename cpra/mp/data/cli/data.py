"""Maintain the data tree itself (as ``catalog`` maintains the catalog side-table).

Commands:

\b
  compact  merge data files, and the matching catalog files, into as few files as
           possible, in place
  delete   remove a model group, one run of it, or part of either, from the data files
           and the catalog

``compact`` covers the whole data tree and catalog by default. ``--variable``,
``--time-unit`` and ``--grid`` narrow it to the matching datasets; ``--model-group-id``
with ``--scenario-id`` narrows it to the datasets one run appears in, and within those to
the run's own files where they have directories of their own (COGs, daily Parquet).
Annual/decadal Parquet holds every run in one directory, so there that directory is
compacted whole, other runs included. What is already compact is left alone. The logic is
``cpra.mp.data.compaction``, which ``backup --compact`` also runs before archiving.

``delete`` takes ``--model-group-id``, and ``--scenario-id`` to delete one run only.
``--filter NAME=VALUE[,VALUE...]`` (repeatable) and ``--years FIRST:LAST`` delete only the
part of it with those dimension values and calendar years; the same
``--variable``/``--time-unit``/``--grid`` filters narrow it to some datasets. It works on
compacted data: shared annual/decadal and catalog files are rewritten without the
selected rows. The logic is ``cpra.mp.data.deletion``.

``--base-path``/``--catalog`` default to the configured ``BASE_PATH``/``CATALOG_PATH``
(``cpra.mp.data.config``), resolved at call time.

Usage:

\b
    python -m cpra.mp.data.cli data compact --dry-run
    python -m cpra.mp.data.cli data compact --variable elev --time-unit annual
    python -m cpra.mp.data.cli data compact --model-group-id 690 --scenario-id 7
    python -m cpra.mp.data.cli data delete --model-group-id 690 --dry-run
    python -m cpra.mp.data.cli data delete --model-group-id 690 --scenario-id 7 --yes
    python -m cpra.mp.data.cli data delete --model-group-id 690 --years 2061: --dry-run
    python -m cpra.mp.data.cli data delete --model-group-id 690 --filter aggregate_type=max
"""

import time

import click

from cpra.mp.data import compaction, delete_data
from cpra.mp.data.backup import inventory_run, run_name
from cpra.mp.data.cli import cli
from cpra.mp.data.compaction import find_datasets
from cpra.mp.data.config import get_base_path, get_catalog_path


@cli.group()
def data():
    """Maintain the data tree."""


@data.command()
@click.option("--variable", default=None, help="Only datasets of this variable.")
@click.option("--time-unit", default=None, help="Only datasets of this time unit.")
@click.option("--grid", default=None, help="Only datasets on this grid.")
# Also read from the environment, so a Kubernetes Job can be started from one suspended
# CronJob template with just the run set (kubectl set env MODEL_GROUP_ID=... SCENARIO_ID=...).
@click.option(
    "--model-group-id", type=int, default=None, envvar="MODEL_GROUP_ID", show_envvar=True, help="Only this run's files."
)
@click.option(
    "--scenario-id",
    type=int,
    default=None,
    envvar="SCENARIO_ID",
    show_envvar=True,
    help="Required with --model-group-id.",
)
@click.option("--base-path", default=None, help="Data root (default: configured BASE_PATH).")
@click.option("--catalog", "catalog_dir", default=None, help="Catalog root (default: configured CATALOG_PATH).")
@click.option("--dry-run", is_flag=True, help="Report what would be compacted; change nothing.")
def compact(variable, time_unit, grid, model_group_id, scenario_id, base_path, catalog_dir, dry_run):
    """Compact data and catalog files in place: everything, or the datasets (and run) selected."""
    base = get_base_path(base_path)
    catalog = get_catalog_path(catalog_dir)
    if not base.is_dir():
        raise click.UsageError(f"--base-path does not exist: {base}")
    if (model_group_id is None) != (scenario_id is None):
        raise click.UsageError("--model-group-id and --scenario-id go together")

    filters = {"variable": variable, "time_unit": time_unit, "grid": grid}
    selected = set(find_datasets(base, catalog, **filters))
    described = ", ".join(f"{name}={value}" for name, value in filters.items() if value is not None)
    if model_group_id is None:
        datasets = sorted(selected)
        scope = described or "everything"
    else:
        name = run_name(model_group_id, scenario_id)
        inventory = inventory_run(base, catalog, model_group_id, scenario_id)
        if not inventory.datasets:
            raise click.ClickException(f"no data or catalog rows found for {name} under {base} / {catalog}")
        for warning in inventory.warnings:
            click.echo(f"  WARNING: {warning}", err=True)
        datasets = [dataset for dataset in inventory.datasets if dataset in selected]
        scope = ", ".join(filter(None, [name, described]))
    if not datasets:
        raise click.ClickException(f"no datasets match {scope} under {base} / {catalog}")

    t0 = time.time()
    click.echo(f"{'would compact' if dry_run else 'compacting'} {scope} ({len(datasets)} dataset(s)):")
    compaction.compact(
        base,
        catalog,
        datasets,
        model_group_id=model_group_id,
        scenario_id=scenario_id,
        dry_run=dry_run,
        echo=click.echo,
    )
    if dry_run:
        click.echo("\nnothing changed (--dry-run)")
    else:
        click.echo(f"\nDONE: compacted {scope} in {time.time() - t0:.1f}s")


@data.command()
@click.option(
    "--model-group-id",
    type=int,
    required=True,
    envvar="MODEL_GROUP_ID",
    show_envvar=True,
    help="Model group to delete.",
)
@click.option(
    "--scenario-id",
    type=int,
    default=None,
    envvar="SCENARIO_ID",
    show_envvar=True,
    help="Delete only this scenario's run (default: every scenario of the model group).",
)
@click.option(
    "--filter",
    "dimension_filters",
    multiple=True,
    metavar="NAME=VALUE[,VALUE...]",
    envvar="DELETE_FILTERS",
    show_envvar=True,
    help="Delete only data with one of these values of a partition or metadata dimension "
    "(e.g. aggregate_type=mean). Repeatable; the environment variable takes several, "
    "space-separated.",
)
@click.option(
    "--years",
    default=None,
    metavar="FIRST:LAST",
    envvar="DELETE_YEARS",
    show_envvar=True,
    help="Delete only these calendar years, inclusive: 2061:2070, 2061: or :2030, or one year. "
    "Decadal data goes by each decade's start year.",
)
@click.option("--variable", default=None, help="Only datasets of this variable.")
@click.option("--time-unit", default=None, help="Only datasets of this time unit.")
@click.option("--grid", default=None, help="Only datasets on this grid.")
@click.option("--base-path", default=None, help="Data root (default: configured BASE_PATH).")
@click.option("--catalog", "catalog_dir", default=None, help="Catalog root (default: configured CATALOG_PATH).")
@click.option("--dry-run", is_flag=True, help="Report what would be deleted; change nothing.")
@click.option("--yes", is_flag=True, help="Delete without asking for confirmation.")
def delete(
    model_group_id,
    scenario_id,
    dimension_filters,
    years,
    variable,
    time_unit,
    grid,
    base_path,
    catalog_dir,
    dry_run,
    yes,
):
    """Delete a model group, one run of it, or part of either, from the data files and
    the catalog."""
    from cpra.mp.data.deletion import Selection

    base = get_base_path(base_path)
    catalog = get_catalog_path(catalog_dir)
    if not base.is_dir():
        raise click.UsageError(f"--base-path does not exist: {base}")

    dimensions = _parse_filters(dimension_filters)
    year_range = _parse_years(years)
    try:
        selection = Selection.parse(model_group_id, scenario_id, dimensions, year_range)
    except ValueError as error:
        raise click.UsageError(str(error)) from error
    datasets = {"variable": variable, "time_unit": time_unit, "grid": grid}
    scope = ", ".join(
        [selection.describe(), *(f"{name}={value}" for name, value in datasets.items() if value is not None)]
    )
    kwargs = dict(
        base_path=base,
        catalog_path=catalog,
        model_group_id=model_group_id,
        scenario_id=scenario_id,
        dimensions=dimensions,
        years=year_range,
        **datasets,
    )

    removals = delete_data(**kwargs, dry_run=True, echo=click.echo)
    if not removals:
        raise click.ClickException(f"nothing to delete for {scope} under {base} / {catalog}")
    if dry_run:
        click.echo("\nnothing changed (--dry-run)")
        return
    if not yes:
        click.confirm(f"Delete {scope} ({len(removals)} item(s) above)?", abort=True)

    t0 = time.time()
    click.echo(f"deleting {scope}:")
    delete_data(**kwargs, echo=click.echo)
    click.echo(f"\nDONE: deleted {scope} in {time.time() - t0:.1f}s")


def _parse_filters(filters) -> dict[str, list[str]]:
    dimensions = {}
    for item in filters:
        name, sep, values = item.partition("=")
        if not sep or not name or not values:
            raise click.BadParameter(f"{item!r} is not NAME=VALUE[,VALUE...]", param_hint="--filter")
        dimensions.setdefault(name, []).extend(values.split(","))
    return dimensions


def _parse_years(years) -> tuple[int | None, int | None] | None:
    if not years:
        return None
    first, sep, last = years.partition(":")
    try:
        bounds = tuple(int(year) if year else None for year in ((first, last) if sep else (first, first)))
    except ValueError:
        raise click.BadParameter(f"{years!r} is not FIRST:LAST", param_hint="--years") from None
    return bounds
