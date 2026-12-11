"""Tests for deleting runs -- cpra/mp/data/deletion.py and `data delete` in
cpra/mp/data/cli/data.py.

The tree is compacted before each delete, which is the case that matters: annual Parquet
then holds every run in one file, so deleting a run means rewriting that file without its
rows, not removing files.

All data lives under tmp_path -- never the real data/ directory (see repo CLAUDE.md).
"""

import datetime
import hashlib

import polars as pl
import pytest
import rasterio
from click.testing import CliRunner

import cpra.mp.data.cli.backup
import cpra.mp.data.cli.data  # noqa: F401  (registers `data compact`/`data delete` on `cli`)
from cpra.mp.data import compaction, delete_data
from cpra.mp.data.backup import inventory_run, restore_archive
from cpra.mp.data.cli import cli
from cpra.mp.data.deletion import Selection, trim_catalog
from cpra.mp.data.tabular import write_parquet
from tests.factories import daily_frame, write_annual_dataset, write_raster_dataset
from tests.test_backup import ANNUAL_DIR, DAILY_DIR, OTHER_RUNS, RASTER_DIR, RUN, _backup, _read, _write_run

GROUP_SIBLING = {"model_group_id": 500, "scenario_id": 8}
OTHER_GROUP = {"model_group_id": 501, "scenario_id": 7}


@pytest.fixture
def tree(tmp_path, monkeypatch):
    """A compacted data tree and catalog holding RUN and OTHER_RUNS."""
    from cpra.mp.data import config

    base, catalog = tmp_path / "data", tmp_path / "catalog"
    base.mkdir()
    monkeypatch.setattr(config, "CATALOG_PATH", catalog)
    for run in [RUN, *OTHER_RUNS]:
        _write_run(base, catalog, run)
    compaction.compact(base, catalog, compaction.find_datasets(base, catalog), echo=lambda _: None)
    assert len(list((base / ANNUAL_DIR).glob("*.parquet"))) == 1
    return base, catalog


def _snapshot(*roots):
    return {
        path: hashlib.sha256(path.read_bytes()).hexdigest()
        for root in roots
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def _present(base, catalog, run):
    return bool(inventory_run(base, catalog, run["model_group_id"], run["scenario_id"]).members)


def _rows(base, catalog, run):
    return {
        "annual": _read(base, ANNUAL_DIR, run),
        "daily": _read(base, DAILY_DIR, run),
        "catalog": _read(catalog, ANNUAL_DIR, run),
        "rasters": sorted(compaction.run_dir(base, RASTER_DIR, **run).rglob("*.tif")),
    }


def _assert_same(before, after):
    for key in before:
        if isinstance(before[key], pl.DataFrame):
            assert before[key].equals(after[key]), key
        else:
            assert before[key] == after[key], key


def test_deleting_a_run_leaves_every_other_run_untouched(tree):
    base, catalog = tree
    kept = {tuple(run.values()): _rows(base, catalog, run) for run in OTHER_RUNS}

    delete_data(base_path=base, catalog_path=catalog, echo=lambda _: None, **RUN)

    assert not _present(base, catalog, RUN)
    for run in OTHER_RUNS:
        _assert_same(kept[tuple(run.values())], _rows(base, catalog, run))
    # Annual rows were removed from the shared file in place, not by adding a file.
    assert len(list((base / ANNUAL_DIR).glob("*.parquet"))) == 1


def test_deleting_a_model_group_removes_all_its_scenarios(tree):
    base, catalog = tree
    kept = _rows(base, catalog, OTHER_GROUP)

    delete_data(model_group_id=500, base_path=base, catalog_path=catalog, echo=lambda _: None)

    assert not _present(base, catalog, RUN)
    assert not _present(base, catalog, GROUP_SIBLING)
    _assert_same(kept, _rows(base, catalog, OTHER_GROUP))
    assert not list(base.rglob("model_group_id=500"))


def test_dataset_filters_narrow_the_delete(tree):
    base, catalog = tree

    delete_data(variable="ssf", base_path=base, catalog_path=catalog, echo=lambda _: None, **RUN)

    assert _read(base, ANNUAL_DIR, RUN).is_empty()
    assert _read(catalog, ANNUAL_DIR, RUN).is_empty()
    assert not _read(base, DAILY_DIR, RUN).is_empty()
    assert any((base / RASTER_DIR / "model_group_id=500" / "scenario_id=7").rglob("*.tif"))


def test_dry_run_changes_nothing(tree):
    base, catalog = tree
    before = _snapshot(base, catalog)

    removals = delete_data(model_group_id=500, base_path=base, catalog_path=catalog, dry_run=True, echo=lambda _: None)

    assert removals
    assert _snapshot(base, catalog) == before


def test_deleting_the_last_run_in_a_file_removes_the_file(tree):
    base, catalog = tree
    for run in [RUN, *OTHER_RUNS]:
        delete_data(variable="ssf", base_path=base, catalog_path=catalog, echo=lambda _: None, **run)

    assert not (base / ANNUAL_DIR).exists()
    assert not (catalog / ANNUAL_DIR).exists()


def test_delete_is_idempotent(tree):
    base, catalog = tree
    delete_data(base_path=base, catalog_path=catalog, echo=lambda _: None, **RUN)
    after_first = _snapshot(base, catalog)

    assert delete_data(base_path=base, catalog_path=catalog, echo=lambda _: None, **RUN) == []
    assert _snapshot(base, catalog) == after_first


def test_a_deleted_run_can_be_restored_from_its_backup(tree, tmp_path):
    base, catalog = tree
    before = _rows(base, catalog, RUN)
    archive = _backup(base, catalog, tmp_path / "backups")

    delete_data(base_path=base, catalog_path=catalog, echo=lambda _: None, **RUN)
    restore_archive(archive, base, catalog, echo=lambda _: None)

    _assert_same(before, _rows(base, catalog, RUN))


def _invoke(*args, input=None):
    return CliRunner().invoke(cli, [str(arg) for arg in args], input=input)


def test_cli_deletes_after_confirmation(tree):
    base, catalog = tree
    args = ("data", "delete", "--model-group-id", 500, "--scenario-id", 7, "--base-path", base, "--catalog", catalog)

    declined = _invoke(*args, input="n\n")
    assert declined.exit_code != 0
    assert _present(base, catalog, RUN)

    result = _invoke(*args, "--yes")
    assert result.exit_code == 0, result.output
    assert "DONE" in result.output
    assert not _present(base, catalog, RUN)
    assert _present(base, catalog, GROUP_SIBLING)


def test_cli_reads_the_run_from_the_environment(tree):
    base, catalog = tree
    result = CliRunner(env={"MODEL_GROUP_ID": "500", "SCENARIO_ID": ""}).invoke(
        cli, ["data", "delete", "--base-path", str(base), "--catalog", str(catalog), "--yes"]
    )
    assert result.exit_code == 0, result.output
    assert not _present(base, catalog, RUN)
    assert not _present(base, catalog, GROUP_SIBLING)


def test_cli_refuses_a_model_group_that_is_not_there(tree):
    base, catalog = tree
    before = _snapshot(base, catalog)
    result = _invoke("data", "delete", "--model-group-id", 999, "--base-path", base, "--catalog", catalog, "--yes")
    assert result.exit_code != 0
    assert "nothing to delete" in result.output
    assert _snapshot(base, catalog) == before


def test_each_dataset_loses_its_catalog_rows_after_its_data(tree):
    # The tile cache keys on catalog file stats; changing them before the data is gone
    # would let a tile rendered from the deleted data be cached under the new key.
    base, catalog = tree
    removals = delete_data(model_group_id=500, base_path=base, catalog_path=catalog, dry_run=True, echo=lambda _: None)

    def dataset(removal):
        return removal.path.relative_to(removal.root).parts[:3]

    for i, removal in enumerate(removals):
        if removal.root == catalog:
            later = removals[i + 1 :]
            assert not any(r.root == base and dataset(r) == dataset(removal) for r in later)
    assert {dataset(r) for r in removals if r.root == catalog} == {dataset(r) for r in removals if r.root == base}


def test_delete_removes_staging_a_killed_run_left_behind(tree):
    base, catalog = tree
    leftover = base / ".compact-killed"
    leftover.mkdir()
    (leftover / "half-written.parquet").write_bytes(b"partial")

    delete_data(base_path=base, catalog_path=catalog, echo=lambda _: None, **RUN)

    assert not leftover.exists()


# --- Deleting part of a run --------------------------------------------------------------

YEARS = (2030, 2031, 2032, 2033)


@pytest.fixture
def years_tree(tmp_path, monkeypatch):
    """A compacted tree holding RUN and OTHER_RUNS over YEARS, daily data included."""
    from cpra.mp.data import config

    base, catalog = tmp_path / "data", tmp_path / "catalog"
    base.mkdir()
    monkeypatch.setattr(config, "CATALOG_PATH", catalog)
    days = [datetime.date(year, month, 1) for year in YEARS for month in (1, 7)]
    for run in [RUN, *OTHER_RUNS]:
        write_annual_dataset(base, years=YEARS, **run)
        write_parquet(daily_frame(days=days, **run), base_path=base, catalog_path=catalog, validate=False)
        write_raster_dataset(base, years=YEARS, **run)
    compaction.compact(base, catalog, compaction.find_datasets(base, catalog), echo=lambda _: None)
    return base, catalog


def _years(frame, column="calendar_year"):
    values = frame[column] if column == "calendar_year" else frame[column].dt.year()
    return sorted(set(values.to_list()))


def _band_years(base, run):
    """``{calendar year: the band's pixel value}`` for a run's COGs, read from the files."""
    found = {}
    for path in compaction.run_dir(base, RASTER_DIR, **run).rglob("*.tif"):
        with rasterio.open(path) as cog:
            for band, description in enumerate(cog.descriptions, start=1):
                year = int(description.split("=")[1])
                assert year not in found
                found[year] = int(cog.read(band).max())
    return found


def _extents(catalog, dataset_dir, run, cal="calendar_year"):
    frame = _read(catalog, dataset_dir, run)
    if cal == "calendar_day":
        frame = frame.with_columns(pl.col(f"{cal}_min", f"{cal}_max").dt.year())
    return sorted(frame.select(f"{cal}_min", f"{cal}_max", f"{cal}_count").unique().rows())


def _delete(base, catalog, **kwargs):
    return delete_data(base_path=base, catalog_path=catalog, echo=lambda _: None, **{**RUN, **kwargs})


def test_a_year_range_deletes_only_those_years_of_the_run(years_tree):
    base, catalog = years_tree
    kept = {tuple(run.values()): _rows(base, catalog, run) for run in OTHER_RUNS}
    daily_extents = _extents(catalog, DAILY_DIR, RUN, "calendar_day")

    _delete(base, catalog, years=(2032, None))

    assert _years(_read(base, ANNUAL_DIR, RUN)) == [2030, 2031]
    assert _years(_read(base, DAILY_DIR, RUN), "calendar_day") == [2030, 2031]
    # Each kept band still holds its own year's pixels (write_raster_dataset fills with the year).
    assert _band_years(base, RUN) == {2030: 2030, 2031: 2031}
    assert _extents(catalog, ANNUAL_DIR, RUN) == [(2030, 2031, 2)]
    assert _extents(catalog, RASTER_DIR, RUN) == [(2030, 2031, 2)]
    assert _extents(catalog, DAILY_DIR, RUN, "calendar_day") == [row for row in daily_extents if row[1] <= 2031]
    for run in OTHER_RUNS:
        _assert_same(kept[tuple(run.values())], _rows(base, catalog, run))
    assert _band_years(base, GROUP_SIBLING) == {year: year for year in YEARS}


def test_a_range_inside_the_run_splits_its_catalog_extent(years_tree):
    base, catalog = years_tree

    _delete(base, catalog, years=(2031, 2032))

    assert _years(_read(base, ANNUAL_DIR, RUN)) == [2030, 2033]
    assert _band_years(base, RUN) == {2030: 2030, 2033: 2033}
    assert _extents(catalog, ANNUAL_DIR, RUN) == [(2030, 2030, 1), (2033, 2033, 1)]
    assert _extents(catalog, RASTER_DIR, RUN) == [(2030, 2030, 1), (2033, 2033, 1)]


def test_compacting_after_deleting_the_middle_of_a_cog_keeps_every_year(tmp_path, monkeypatch):
    # compact_cog unlinks every file a rewritten run touched, so a COG whose bands span two
    # runs would lose the second one.
    from cpra.mp.data import config

    base, catalog = tmp_path / "data", tmp_path / "catalog"
    base.mkdir()
    monkeypatch.setattr(config, "CATALOG_PATH", catalog)
    write_raster_dataset(base, years=range(2000, 2030), **RUN)
    compaction.compact(base, catalog, compaction.find_datasets(base, catalog), echo=lambda _: None)

    _delete(base, catalog, years=(2015, 2015))
    compaction.compact(base, catalog, compaction.find_datasets(base, catalog), echo=lambda _: None)

    kept = {year: year for year in range(2000, 2030) if year != 2015}
    assert _band_years(base, RUN) == kept
    assert _extents(catalog, RASTER_DIR, RUN) == [(2000, 2014, 15), (2016, 2029, 14)]


def test_deleting_every_year_removes_the_run(years_tree):
    base, catalog = years_tree

    _delete(base, catalog, years=(None, 2040))

    assert not _present(base, catalog, RUN)
    assert not compaction.run_dir(base, RASTER_DIR, **RUN).exists()
    assert _present(base, catalog, GROUP_SIBLING)


def test_a_partial_delete_is_idempotent(years_tree):
    base, catalog = years_tree
    _delete(base, catalog, years=(2032, 2033))
    after_first = _snapshot(base, catalog)

    assert _delete(base, catalog, years=(2032, 2033)) == []
    assert _snapshot(base, catalog) == after_first


def test_a_dimension_filter_deletes_only_matching_data(years_tree):
    base, catalog = years_tree
    annual = _rows(base, catalog, RUN)["annual"]

    assert _delete(base, catalog, dimensions={"aggregate_type": "max"}) == []
    _delete(base, catalog, dimensions={"aggregate_type": ["mean"]})

    assert _read(base, DAILY_DIR, RUN).is_empty()
    assert _read(catalog, DAILY_DIR, RUN).is_empty()
    # Data without the dimension is never selected by it.
    assert _read(base, ANNUAL_DIR, RUN).equals(annual)
    assert _band_years(base, RUN)
    assert not _read(base, DAILY_DIR, GROUP_SIBLING).is_empty()


def test_a_metadata_filter_selects_cog_bands_by_their_tags(years_tree):
    base, catalog = years_tree

    _delete(base, catalog, dimensions={"model": "icm_v2023.0.0"}, years=(2033, 2033))

    assert _band_years(base, RUN) == {2030: 2030, 2031: 2031, 2032: 2032}
    # Daily rows carry the same model in a column.
    assert _years(_read(base, DAILY_DIR, RUN), "calendar_day") == [2030, 2031, 2032]


@pytest.mark.parametrize(
    ("dimensions", "years"),
    [
        ({"calendar_year": 2030}, None),
        ({"variable": "ssf"}, None),
        ({"nope": 1}, None),
        ({"fragility_scenario": "abc"}, None),
        ({}, (2033, 2030)),
        ({}, (None, None)),
    ],
)
def test_selection_refuses_what_it_cannot_delete_by(dimensions, years):
    with pytest.raises(ValueError):
        Selection.parse(500, 7, dimensions, years)


def test_trimming_a_decadal_catalog_row_keeps_the_decades_left():
    frame = pl.DataFrame(
        {
            "model_group_id": [500, 501],
            "calendar_year_min": [2030, 2030],
            "calendar_year_max": [2060, 2060],
            "calendar_year_count": [4, 4],
            "calendar_day_min": [None, None],
            "calendar_day_max": [None, None],
            "calendar_day_count": [None, None],
        },
        schema_overrides={
            "model_group_id": pl.Int32,
            "calendar_year_min": pl.Int32,
            "calendar_year_max": pl.Int32,
            "calendar_day_min": pl.Date,
            "calendar_day_max": pl.Date,
            "calendar_day_count": pl.Int64,
        },
    )

    trimmed, changed = trim_catalog(frame, Selection.parse(500, years=(2041, 2050)), "decadal")

    assert changed == 1
    assert sorted(
        trimmed.select("model_group_id", "calendar_year_min", "calendar_year_max", "calendar_year_count").rows()
    ) == [
        (500, 2030, 2040, 2),
        (500, 2060, 2060, 1),
        (501, 2030, 2060, 4),
    ]


def test_cli_takes_filters_and_years_from_the_environment(years_tree):
    base, catalog = years_tree
    env = {
        "MODEL_GROUP_ID": "500",
        "SCENARIO_ID": "7",
        "DELETE_YEARS": "2032:",
        "DELETE_FILTERS": "aggregate_type=mean",
    }
    result = CliRunner(env=env).invoke(
        cli, ["data", "delete", "--base-path", str(base), "--catalog", str(catalog), "--yes"]
    )
    assert result.exit_code == 0, result.output
    assert "aggregate_type=mean" in result.output and "calendar years 2032-" in result.output

    assert _years(_read(base, DAILY_DIR, RUN), "calendar_day") == [2030, 2031]
    assert _years(_read(base, ANNUAL_DIR, RUN)) == list(YEARS)


def test_cli_rejects_a_malformed_filter(years_tree):
    base, catalog = years_tree
    for args in (
        ("--filter", "aggregate_type"),
        ("--years", "soon"),
        ("--years", ":"),
        ("--filter", "calendar_year=2030"),
        ("--filter", "fragility_scenario=300"),
    ):
        result = _invoke("data", "delete", "--model-group-id", 500, "--base-path", base, "--catalog", catalog, *args)
        assert result.exit_code == 2, result.output
