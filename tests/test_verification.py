"""Tests for checking the data tree against the catalog -- cpra/mp/data/verification.py and
`data verify` in cpra/mp/data/cli/data.py.

Each test breaks a compacted tree the way a hand edit or a stray write would and checks
that verify reports it, in the dataset it happened in and nowhere else.

All data lives under tmp_path -- never the real data/ directory (see repo CLAUDE.md).
"""

import shutil

import polars as pl
import pytest
from click.testing import CliRunner

import cpra.mp.data.cli.data  # noqa: F401  (registers `data verify` on `cli`)
from cpra.mp.data import compaction, delete_data
from cpra.mp.data.cli import cli
from cpra.mp.data.verification import verify
from tests.test_backup import ANNUAL_DIR, DAILY_DIR, OTHER_RUNS, RASTER_DIR, RUN, _write_run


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
    return base, catalog


def _reports(base, catalog, **kwargs):
    return {report.dataset: report for report in verify(base, catalog, **kwargs)}


def _problems(base, catalog, **kwargs):
    """``{dataset: {problem: frame}}`` for the datasets with problems."""
    return {dataset: r.problems for dataset, r in _reports(base, catalog, **kwargs).items() if r.problems}


def _verify_cli(base, catalog, *args):
    return CliRunner().invoke(cli, ["data", "verify", "--base-path", str(base), "--catalog", str(catalog), *args])


def test_a_compacted_tree_is_consistent(tree):
    reports = _reports(*tree)
    assert set(reports) == {ANNUAL_DIR, DAILY_DIR, RASTER_DIR}
    assert all(report.ok for report in reports.values())


def test_a_tree_after_a_partial_delete_is_consistent(tree):
    base, catalog = tree
    delete_data(RUN["model_group_id"], RUN["scenario_id"], years=(2031, None), base_path=base, catalog_path=catalog)
    assert _problems(base, catalog) == {}


def test_data_deleted_by_hand_leaves_catalog_rows_without_data(tree):
    base, catalog = tree
    shutil.rmtree(compaction.run_dir(base, RASTER_DIR, **RUN))

    problems = _problems(base, catalog)
    assert set(problems) == {RASTER_DIR}
    assert set(problems[RASTER_DIR]) == {"catalog_only"}
    missing = problems[RASTER_DIR]["catalog_only"]
    assert missing.select("model_group_id", "scenario_id").unique().to_dicts() == [RUN]
    assert missing["calendar_year_min"].to_list() == [2030]
    assert missing["calendar_year_max"].to_list() == [2031]


def test_catalog_deleted_by_hand_leaves_data_without_catalog_rows(tree):
    base, catalog = tree
    for path in (catalog / ANNUAL_DIR).glob("*.parquet"):
        frame = pl.read_parquet(path, hive_partitioning=False)
        frame.filter(
            (pl.col("model_group_id") != RUN["model_group_id"]) | (pl.col("scenario_id") != RUN["scenario_id"])
        ).write_parquet(path)

    problems = _problems(base, catalog)
    assert set(problems) == {ANNUAL_DIR}
    assert set(problems[ANNUAL_DIR]) == {"data_only"}
    assert problems[ANNUAL_DIR]["data_only"].select("model_group_id", "scenario_id").unique().to_dicts() == [RUN]


def test_a_run_written_again_is_in_two_data_files_and_two_catalog_rows(tree):
    base, catalog = tree
    _write_run(base, catalog, RUN, years=(2031,))

    problems = _problems(base, catalog)
    assert set(problems) == {ANNUAL_DIR, DAILY_DIR, RASTER_DIR}
    for found in problems.values():
        assert set(found) == {"data_duplicates", "catalog_duplicates"}
        for frame in found.values():
            assert frame.select("model_group_id", "scenario_id").unique().to_dicts() == [RUN]
            assert all(", " in files for files in frame["files"])
    raster = problems[RASTER_DIR]["data_duplicates"]
    assert raster.select("calendar_year_min", "calendar_year_max").rows() == [(2031, 2031)]


def test_an_unreadable_file_is_reported(tree):
    base, catalog = tree
    broken = next((base / ANNUAL_DIR).glob("*.parquet"))
    broken.write_bytes(b"not parquet")

    report = _reports(base, catalog)[ANNUAL_DIR]
    assert [path for path, _ in report.unreadable] == [broken]
    assert not report.ok


def test_model_group_id_checks_only_that_model_group(tree):
    base, catalog = tree
    other = OTHER_RUNS[1]
    shutil.rmtree(compaction.run_dir(base, RASTER_DIR, **other))

    assert set(_problems(base, catalog, model_group_id=other["model_group_id"])) == {RASTER_DIR}
    assert _problems(base, catalog, model_group_id=RUN["model_group_id"]) == {}


def test_cli_exits_0_on_a_consistent_tree(tree):
    result = _verify_cli(*tree)
    assert result.exit_code == 0, result.output
    assert f"{RASTER_DIR}: ok" in result.output
    assert "3 dataset(s), 0 with problems" in result.output


def test_cli_exits_1_and_names_the_problem(tree):
    base, catalog = tree
    shutil.rmtree(compaction.run_dir(base, RASTER_DIR, **RUN))

    result = _verify_cli(base, catalog)
    assert result.exit_code == 1, result.output
    assert "2 value(s) in the catalog but not the data, in 1 run(s)" in result.output
    assert "model_group_id=500, scenario_id=7" in result.output
    assert "3 dataset(s), 1 with problems" in result.output


@pytest.mark.parametrize("args", [["--variable", "nope"], ["--model-group-id", "1", "--grid", "nope"]])
def test_cli_fails_when_nothing_matches(tree, args):
    result = _verify_cli(*tree, *args)
    assert result.exit_code == 1
    assert "no datasets found" in result.output
