"""Check that the data tree and the catalog agree: the logic behind ``data verify``.

Both sides are reduced to the same shape, one row per dimension combination per calendar
value (a year, a month, a day), with the file it came from:

* **Data**: every Parquet file's distinct dimension values (its directories' dimensions
  included, for daily files that don't repeat them) and every COG band's (dimensions from
  its path and tags, the calendar value from its band description), as ``catalog build``
  reads them.
* **Catalog**: every catalog row expanded over its calendar extent.

Then a dataset is consistent when no combination and calendar value is in two data files
(a run written twice, or a reload on top of a compacted file), none is in two catalog
rows, and the two sides hold the same ones. Comparing expanded values, not catalog rows,
means a catalog split or merged differently from what ``catalog build`` would write (after
a compaction, or a partial delete) still matches.

A dataset is compared one model group at a time, so memory follows the largest model
group, not the dataset: daily data expands to a value per day. Files shared by every run
(annual/decadal Parquet) are read once, since their distinct values are few.

Reads only. A file that can't be read is reported, not skipped silently. ``grid_cell``
and ``value`` are not compared: the check is at the catalog's granularity, so two copies
of a row within one file go unnoticed.
"""

from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

import polars as pl
import pyarrow.parquet as pq

from cpra.mp.data.catalog import EXCLUDE, cal_for, cast_str, contiguous_runs, parse_path_dims, unify_dtypes
from cpra.mp.data.compaction import DATASET_DIMS, find_datasets
from cpra.mp.data.deletion import _BATCH_SIZE, _expand_extent, _path_dims, _with_path_dims
from cpra.mp.data.dimensions import DIMENSIONS, METADATA_DIMENSIONS
from cpra.mp.data.raster import _read_cog_band_rows

SOURCE = "__source"
GROUP = "model_group_id"

PROBLEMS = {
    "data_duplicates": "in more than one data file",
    "catalog_duplicates": "in more than one catalog row",
    "catalog_only": "in the catalog but not the data",
    "data_only": "in the data but not the catalog",
}


@dataclass
class DatasetReport:
    """What ``verify`` found in one dataset. Each of ``problems`` (keyed as ``PROBLEMS``)
    holds one row per dimension combination and contiguous calendar run: the dimensions,
    ``<calendar>_min``/``_max``/``_count``, and for duplicates the ``files`` involved."""

    dataset: str
    calendar: str
    unreadable: list[tuple[Path, str]] = field(default_factory=list)
    problems: dict[str, pl.DataFrame] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.unreadable and not self.problems


def verify(base_path, catalog_path, *, model_group_id=None, **filters) -> Iterator[DatasetReport]:
    """A ``DatasetReport`` for every dataset in the data tree or the catalog, in order.
    ``filters`` narrow it by ``variable``/``time_unit``/``grid``; ``model_group_id``
    checks only that model group's data and catalog rows."""
    base_path, catalog_path = Path(base_path), Path(catalog_path)
    if model_group_id is not None:
        model_group_id = DIMENSIONS[GROUP].cast(model_group_id)
    for dataset in find_datasets(base_path, catalog_path, **filters):
        yield verify_dataset(base_path, catalog_path, dataset, model_group_id)


def verify_dataset(base_path: Path, catalog_path: Path, dataset: str, model_group_id=None) -> DatasetReport:
    time_unit = parse_path_dims(dataset)["time_unit"]
    cal = cal_for(time_unit)
    report = DatasetReport(dataset, cal)
    data_dir = base_path / dataset
    run_files, shared_files = _data_files(data_dir)
    shared = _coverage(base_path, data_dir, shared_files, report)
    catalog = _catalog_rows(catalog_path / dataset, report)

    if model_group_id is not None:
        groups = [model_group_id]
    else:
        groups = set(run_files)
        groups |= {g for frame in (shared, catalog) if GROUP in frame.columns for g in frame[GROUP].unique()}
        groups = sorted(groups, key=lambda g: (g is None, g))
    found = {name: [] for name in PROBLEMS}
    for group in groups:
        data = pl.concat(
            [_of_group(shared, group), _coverage(base_path, data_dir, run_files.get(group, []), report)],
            how="diagonal_relaxed",
        )
        expanded = _expand(_of_group(catalog, group), cal, time_unit)
        for name, frame in _compare(*_align(data, expanded), cal, time_unit).items():
            found[name].append(frame)
    for name, frames in found.items():
        if frames := [frame for frame in frames if frame.height]:
            runs = pl.concat(frames, how="diagonal_relaxed")
            report.problems[name] = runs.sort([c for c in runs.columns if not c.startswith(cal)], nulls_last=True)
    return report


def _compare(data: pl.DataFrame, catalog: pl.DataFrame, cal: str, time_unit: str) -> dict[str, pl.DataFrame]:
    """Each of ``PROBLEMS`` between one model group's data and catalog values, as runs."""
    keys = [c for c in data.columns if c != SOURCE]
    data_keys, catalog_keys = data.select(keys).unique(), catalog.select(keys).unique()
    found = {
        "data_duplicates": _duplicates(data, keys),
        "catalog_duplicates": _duplicates(catalog, keys),
        "catalog_only": catalog_keys.join(data_keys, on=keys, how="anti", nulls_equal=True),
        "data_only": data_keys.join(catalog_keys, on=keys, how="anti", nulls_equal=True),
    }
    return {
        name: contiguous_runs(frame, [c for c in frame.columns if c != cal], cal, time_unit)
        for name, frame in found.items()
        if frame.height
    }


def _of_group(frame: pl.DataFrame, group) -> pl.DataFrame:
    """``frame``'s rows of model group ``group`` (``None``: rows without one)."""
    if GROUP not in frame.columns:
        return frame if group is None else frame.clear()
    return frame.filter(pl.col(GROUP).eq_missing(pl.lit(group, dtype=DIMENSIONS[GROUP].dtype)))


def _key_columns(names) -> list[str]:
    return [c for c in names if c in DIMENSIONS and c not in EXCLUDE and c not in DATASET_DIMS]


def _data_files(directory: Path) -> tuple[dict, list[Path]]:
    """``directory``'s Parquet and COG files, skipping hidden (staging) directories: those
    under a ``model_group_id=`` directory by model group, and the rest (shared by every
    run)."""
    runs, shared = {}, []
    if not directory.is_dir():
        return runs, shared
    for path in sorted(p for suffix in (".parquet", ".tif") for p in directory.rglob(f"*{suffix}")):
        parts = path.relative_to(directory).parts
        if any(part.startswith(".") for part in parts) or not path.is_file():
            continue
        group = parse_path_dims(Path(*parts[:-1])).get(GROUP) if len(parts) > 1 else None
        if group is None:
            shared.append(path)
        else:
            runs.setdefault(cast_str(GROUP, group), []).append(path)
    return runs, shared


def _coverage(root: Path, directory: Path, files: list[Path], report: DatasetReport) -> pl.DataFrame:
    """The distinct dimension values in ``files``, ``SOURCE`` naming each one's file
    relative to ``directory``."""
    frames = []
    for path in (f for f in files if f.suffix == ".parquet"):
        try:
            frame = _parquet_coverage(root, path)
        except Exception as error:  # noqa: BLE001 -- report every unreadable file, then go on
            report.unreadable.append((path, f"{type(error).__name__}: {error}"))
            continue
        frames.append(unify_dtypes(frame).with_columns(pl.lit(str(path.relative_to(directory))).alias(SOURCE)))
    if tifs := [f for f in files if f.suffix == ".tif"]:
        frames.append(_raster_coverage(root, directory, tifs, report))
    return pl.concat(frames, how="diagonal_relaxed") if frames else pl.DataFrame()


def _parquet_coverage(root: Path, path: Path) -> pl.DataFrame:
    """The distinct dimension values in ``path``, its directories' included. Batch by batch:
    on the billion-row damage/decadal file, a streaming Polars ``unique`` took 8.5 GB and
    more; this takes under 500 MB. The distinct rows are kept as Python tuples: a
    ``unique()`` frame's strings still point into its whole batch, so keeping the frames
    kept every batch (4.5 GB)."""
    with pq.ParquetFile(path, pre_buffer=False) as file:
        keys = _key_columns(file.schema_arrow.names)
        schema = pl.from_arrow(file.schema_arrow.empty_table().select(keys)).schema
        distinct = set()
        for batch in file.iter_batches(batch_size=_BATCH_SIZE, columns=keys):
            distinct.update(pl.from_arrow(batch).unique().iter_rows())
    return _with_path_dims(pl.DataFrame(list(distinct), schema=schema, orient="row"), _path_dims(root, path))


def _band_rows(paths: list[Path], report: DatasetReport):
    try:
        return list(_read_cog_band_rows(paths))
    except Exception:  # noqa: BLE001 -- some file failed: read them one by one to say which
        rows = []
        for path in paths:
            try:
                rows += _read_cog_band_rows([path])
            except Exception as error:  # noqa: BLE001
                report.unreadable.append((path, f"{type(error).__name__}: {error}"))
        return rows


def _raster_coverage(root: Path, directory: Path, paths: list[Path], report: DatasetReport) -> pl.DataFrame:
    records = []
    for path, _band, name, value, _dtype, _is_legacy, tags in _band_rows(paths, report):
        dims = {
            **parse_path_dims(path.relative_to(root)),
            **{k: v for k, v in tags.items() if k in METADATA_DIMENSIONS},
            name: value,
        }
        records.append({SOURCE: str(path.relative_to(directory)), **{k: v for k, v in dims.items() if k in DIMENSIONS}})
    columns = list(dict.fromkeys(name for record in records for name in record))
    frame = pl.DataFrame(
        {
            name: [record.get(name) for record in records]
            if name == SOURCE
            else [None if name not in record else cast_str(name, record[name]) for record in records]
            for name in columns
        }
    )
    return unify_dtypes(frame.select(SOURCE, *_key_columns(frame.columns)))


def _catalog_rows(directory: Path, report: DatasetReport) -> pl.DataFrame:
    """Every catalog row, ``SOURCE`` naming its file (relative to ``directory``, as data
    files are to theirs) and row."""
    frames = []
    for path in sorted(directory.glob("*.parquet")) if directory.is_dir() else []:
        try:
            # One file at a time: files from different writers have different columns.
            frame = pl.read_parquet(path, hive_partitioning=False)
        except Exception as error:  # noqa: BLE001
            report.unreadable.append((path, f"{type(error).__name__}: {error}"))
            continue
        name = str(path.relative_to(directory))
        frames.append(frame.with_row_index(SOURCE).with_columns(pl.format(f"{name} row {{}}", pl.col(SOURCE))))
    return unify_dtypes(pl.concat(frames, how="diagonal_relaxed")) if frames else pl.DataFrame()


def _expand(catalog: pl.DataFrame, cal: str, time_unit: str) -> pl.DataFrame:
    """``catalog``'s rows, one per calendar value of their extent."""
    if catalog.is_empty():
        return catalog
    return (
        catalog.with_columns(_expand_extent(cal, time_unit).alias(cal))
        .explode(cal)
        .select(SOURCE, *_key_columns(catalog.columns), cal)
    )


def _align(*frames: pl.DataFrame) -> list[pl.DataFrame]:
    """``frames`` with the same columns, in the same order, a column one lacks all null."""
    names = _key_columns(dict.fromkeys(c for frame in frames for c in frame.columns))
    schema = {SOURCE: pl.String, **{c: DIMENSIONS[c].dtype for c in names}}
    return [
        pl.DataFrame(schema=schema)
        if frame.is_empty()
        else frame.with_columns(pl.lit(None, dtype=t).alias(c) for c, t in schema.items() if c not in frame.columns)
        .select(list(schema))
        .cast(schema)
        for frame in frames
    ]


def _duplicates(frame: pl.DataFrame, keys: list[str]) -> pl.DataFrame:
    """The ``keys`` combinations in more than one ``SOURCE``, with the ``files`` they are in."""
    sources = pl.col(SOURCE).str.replace(r" row \d+$", "")
    return (
        frame.group_by(keys)
        .agg(pl.len().alias("__n"), sources.unique().sort().str.join(", ").alias("files"))
        .filter(pl.col("__n") > 1)
        .drop("__n")
    )


def describe(report: DatasetReport, examples: int = 5) -> list[str]:
    """``report`` as lines of text: one per problem, then up to ``examples`` of its runs."""
    if report.ok:
        return [f"{report.dataset}: ok"]
    lines = [f"{report.dataset}:"]
    lines += [f"  unreadable: {path} ({error})" for path, error in report.unreadable]
    extent = [f"{report.calendar}_{s}" for s in ("min", "max", "count")]
    for name, runs in report.problems.items():
        lines.append(f"  {runs[extent[2]].sum():,} value(s) {PROBLEMS[name]}, in {runs.height:,} run(s)")
        for row in runs.head(examples).iter_rows(named=True):
            dims = ", ".join(f"{k}={v}" for k, v in row.items() if v is not None and k not in [*extent, "files"])
            first, last, count = (row[c] for c in extent)
            span = f"{first}" if first == last else f"{first} to {last}"
            files = f" [{row['files']}]" if "files" in row else ""
            lines.append(f"    {dims}: {span} ({count}){files}")
        if runs.height > examples:
            lines.append(f"    ... and {runs.height - examples:,} more")
    return lines
