"""Delete a model group, or one of its runs, from the data tree and the catalog: the logic
behind ``data delete`` and ``cpra.mp.data.delete_data``. A ``Selection`` can narrow the
delete to some values of other dimensions (``aggregate_type``, ``model``, ...) and to a
range of calendar years.

What a run leaves on disk decides how it is removed (``cpra.mp.data.backup`` describes the
same layout):

* **COGs and daily Parquet** sit under ``<dataset>/model_group_id=X/scenario_id=Y/``. That
  directory (or the whole ``model_group_id=X/`` one) is removed. A narrower selection
  goes file by file instead: a Parquet file is rewritten without the selected rows, a COG
  without the selected bands (calendar values are bands), and either is removed when
  nothing is left. A COG left with a gap between its bands is split into one file per
  contiguous run, because ``compact_cog`` assumes no file's bands span two runs: it
  would merge the first run and unlink the whole file, losing the rest.
* **Annual/decadal Parquet** keeps every run in one file once compacted, and **the
  catalog** keeps one row per dimension combination, so their files mix runs. Each file
  holding the selection's rows is rewritten without them into a hidden staging directory
  (``cpra.mp.data.staging``) and renamed over the original, so a reader sees either the
  old file or the new one, never both. A file left with no rows is removed instead.
  Catalog rows hold calendar extents, so a year range trims or splits them rather than
  dropping them.

Datasets are handled one at a time, data first and catalog rows last. Reads find data by
listing directories, not through the catalog, but the tile cache keys on the catalog
files' stats (``api.pipeline``): changing them only once the dataset's data is gone means
no tile rendered from the deleted data stays cached under the new key. A delete killed
part-way can leave catalog rows for data that is gone, or part of the data; running it
again finishes it. Directories the delete empties are removed up to the tree root.

Like compaction, this assumes nothing else is writing the same tree at the same time: it
starts by removing staging directories a killed run left behind.
"""

import shutil
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path

import polars as pl
import pyarrow.parquet as pq

from cpra.mp.data import staging
from cpra.mp.data.catalog import (
    CAL_DIMS,
    EXTENT_COLS,
    cal_for,
    cast_str,
    contiguous_runs,
    parse_path_dims,
    unify_dtypes,
)
from cpra.mp.data.compaction import DATASET_DIMS, datasets_under, mixed_parquet_files
from cpra.mp.data.dimensions import DIMENSIONS, METADATA_DIMENSIONS
from cpra.mp.data.grids import GRIDS
from cpra.mp.data.merge import _Writer
from cpra.mp.data.raster import _read_cog_band_rows, _write_run
from cpra.mp.data.tabular import _DEFAULT_ROW_GROUP_SIZE, _write_options
from cpra.mp.data.utils import RANGE_KWARGS, calendar_run_offsets
from cpra.mp.data.variables import VARIABLES

_BATCH_SIZE = 65_536
RUN_DIMS = ("model_group_id", "scenario_id")


@dataclass(frozen=True)
class Selection:
    """The data a delete removes: one model group's (or with ``scenario_id``, one run's)
    rows whose dimensions take one of ``values``' values and whose calendar year falls in
    ``years`` (inclusive; either end ``None`` for open). Data lacking a dimension named in
    ``values`` is never selected. Build one with ``Selection.parse``."""

    model_group_id: int
    scenario_id: int | None = None
    values: Mapping[str, tuple] = field(default_factory=dict)
    years: tuple[int | None, int | None] | None = None

    @classmethod
    def parse(cls, model_group_id, scenario_id=None, dimensions=None, years=None) -> "Selection":
        """Cast and check user input. ``dimensions`` maps a partition or metadata dimension
        to a value or a list of them; ``years`` is ``(first, last)``."""
        values = {}
        for name, value in (dimensions or {}).items():
            dimension = DIMENSIONS.get(name)
            if dimension is None or dimension.type not in ("partition", "metadata") or name in RUN_DIMS:
                msg = (
                    f"can't filter a delete by {name!r}: use a partition or metadata dimension "
                    "(model group, scenario and calendar have their own options; variable, "
                    "time unit and grid select datasets)"
                )
                raise ValueError(msg)
            listed = value if isinstance(value, list | tuple | set | frozenset) else [value]
            try:
                values[name] = tuple(dimension.cast(v) for v in listed)
            except pl.exceptions.PolarsError as error:
                msg = f"{listed} are not all {name} values: {error}"
                raise ValueError(msg) from error
        if years is not None:
            years = tuple(None if year is None else int(year) for year in years)
            if None not in years and years[0] > years[1]:
                msg = f"empty year range {years[0]}-{years[1]}"
                raise ValueError(msg)
            if years == (None, None):
                # Would silently widen to the whole run; say so instead.
                msg = "a year range needs a first or a last year"
                raise ValueError(msg)
        return cls(
            DIMENSIONS["model_group_id"].cast(model_group_id),
            None if scenario_id is None else DIMENSIONS["scenario_id"].cast(scenario_id),
            values,
            years,
        )

    @property
    def whole_runs(self) -> bool:
        """Whether this selects whole runs, so run directories go as they are."""
        return not self.values and self.years is None

    def describe(self) -> str:
        parts = [f"{name}={value}" for name, value in zip(RUN_DIMS, (self.model_group_id, self.scenario_id))]
        parts += [f"{name}={','.join(map(str, values))}" for name, values in self.values.items()]
        if self.years is not None:
            parts.append("calendar years {}-{}".format(*("" if year is None else year for year in self.years)))
        return ", ".join(part for part in parts if not part.endswith("=None"))

    def rows(self, columns, calendar=True) -> pl.Expr | None:
        """An expression selecting this selection's rows of a frame with ``columns``, or
        ``None`` when that frame can hold none of them. ``calendar=False`` leaves out the
        year range, for catalog rows, which hold calendar extents rather than values."""
        columns = set(columns)
        if "model_group_id" not in columns or not set(self.values) <= columns:
            return None
        selected = pl.col("model_group_id") == self.model_group_id
        if self.scenario_id is not None:
            if "scenario_id" not in columns:
                return None
            selected &= pl.col("scenario_id") == self.scenario_id
        for name, values in self.values.items():
            # Not is_in: combined with the other conditions, it took 13 GB counting a
            # billion-row file (Polars 1.41); equality tests stream in under 400 MB.
            dtype = DIMENSIONS[name].dtype
            selected &= pl.any_horizontal(pl.col(name) == pl.lit(value, dtype=dtype) for value in values)
        if calendar and self.years is not None:
            cal = next((cal for cal in CAL_DIMS if cal in columns), None)
            if cal is None:
                return None
            selected &= self.in_years(cal)
        # A null dimension is no selected value: keep the row.
        return selected.fill_null(False)

    def in_years(self, cal) -> pl.Expr:
        year = pl.col(cal) if cal == "calendar_year" else pl.col(cal).dt.year()
        first, last = self.years
        within = pl.lit(True)
        if first is not None:
            within &= year >= first
        if last is not None:
            within &= year <= last
        return within


@dataclass(frozen=True, eq=False)
class Removal:
    """One thing a delete changes: a run directory it removes whole (``removed`` is
    ``None``), or a file it removes ``removed`` of the ``total`` ``unit``s from. ``rewrite``
    writes what the file keeps into the staging directory it's given and returns
    ``(staged, final)`` pairs to publish in order, ``path`` itself last; ``None`` means
    the file goes. ``root`` is the tree (data or catalog) it is in."""

    root: Path
    path: Path
    removed: int | None = None
    total: int = 0
    unit: str = "row"
    rewrite: Callable[[Path], list[tuple[Path, Path]]] | None = None

    def describe(self) -> str:
        where = self.path.relative_to(self.root.parent)
        if self.removed is None:
            n_files = sum(1 for path in self.path.rglob("*") if path.is_file())
            return f"{where}/ ({n_files} file(s))"
        if self.rewrite is None:
            return f"{where} ({self.removed} {self.unit}(s), the whole file)"
        return f"{where} ({self.removed} of {self.total} {self.unit}(s))"


def _selection_dir(dataset_dir: Path, selection: Selection) -> Path:
    directory = dataset_dir / f"model_group_id={selection.model_group_id}"
    return directory if selection.scenario_id is None else directory / f"scenario_id={selection.scenario_id}"


def _path_dims(root: Path, path: Path) -> dict:
    return {name: cast_str(name, value) for name, value in parse_path_dims(path.parent.relative_to(root)).items()}


def _with_path_dims(frame, path_dims: dict):
    """``frame`` plus the dimensions its file's directories name, as columns, for files
    (daily Parquet) that don't repeat them."""
    names = frame.collect_schema().names()
    return frame.with_columns(
        pl.lit(value, dtype=DIMENSIONS[name].dtype).alias(name)
        for name, value in path_dims.items()
        if name not in names
    )


def _parquet_removal(root: Path, path: Path, selection: Selection) -> Removal | None:
    path_dims = _path_dims(root, path)
    # hive_partitioning=False: the file's own columns, plus its directories' as literals.
    lf = _with_path_dims(pl.scan_parquet(path, hive_partitioning=False), path_dims)
    selected = selection.rows(lf.collect_schema().names())
    if selected is None:
        return None
    # The streaming engine reads the few columns a batch at a time; the default one loads
    # them whole (3.8 GB for a billion-row decadal file).
    removed, total = lf.select(selected.sum(), pl.len()).collect(engine="streaming").row(0)
    if not removed:
        return None
    rewrite = None if removed == total else partial(_rewrite_parquet, path, path_dims, selected)
    return Removal(root, path, removed, total, "row", rewrite)


def _rewrite_parquet(path: Path, path_dims: dict, selected: pl.Expr, staging_dir: Path) -> list[tuple[Path, Path]]:
    """Stream ``path`` into staging without the selected rows, encoded as compaction
    encodes it. A Polars ``sink_parquet`` took 2.1 GB on a billion-row file and drops the
    delta/dictionary encodings."""
    staged = staging_dir / path.name
    with pq.ParquetFile(path, pre_buffer=False) as file:
        schema = file.schema_arrow
        writer = _Writer(staged, schema, _DEFAULT_ROW_GROUP_SIZE, _write_options(schema.names, "zstd", 6))
        try:
            for batch in file.iter_batches(batch_size=_BATCH_SIZE):
                kept = _with_path_dims(pl.from_arrow(batch), path_dims).filter(~selected).select(schema.names)
                if kept.height:
                    writer.write(kept.to_arrow().cast(schema))
        finally:
            writer.close()
    return [(staged, path)]


def _cog_removals(root: Path, paths: list[Path], selection: Selection, dataset: dict) -> list[Removal]:
    records, dtypes = [], {}
    for path, band, name, value, dtype, _is_legacy, tags in _read_cog_band_rows(paths):
        dims = {
            **parse_path_dims(path.relative_to(root)),
            **{k: v for k, v in tags.items() if k in METADATA_DIMENSIONS},
        }
        records.append({"__path": str(path), "__band": band, **dims, name: value})
        dtypes[path] = dtype
    if not records:
        return []
    columns = list(dict.fromkeys(name for record in records for name in record))
    frame = pl.DataFrame(
        {
            name: [record.get(name) for record in records]
            if name.startswith("__")
            else [None if name not in record else cast_str(name, record[name]) for record in records]
            for name in columns
        }
    )
    selected = selection.rows(frame.columns)
    if selected is None:
        return []
    frame = frame.with_columns(selected.alias("__selected"))
    cal = cal_for(dataset["time_unit"])
    removals = []
    for path in paths:
        bands = frame.filter(pl.col("__path") == str(path)).sort("__band")
        removed = bands["__selected"].sum()
        if not removed:
            continue
        kept = bands.filter(~pl.col("__selected"))
        rewrite = None
        if kept.height:
            kept = kept.sort(cal)
            runs = calendar_run_offsets(kept[cal], cal, dataset["time_unit"])
            pieces = [
                (piece["__band"].to_list(), piece[cal].to_list())
                for _, piece in kept.with_columns(__run=runs).group_by("__run", maintain_order=True)
            ]
            rewrite = partial(_rewrite_cog, path, pieces, dataset, cal, dtypes[path])
        removals.append(Removal(root, path, removed, bands.height, "band", rewrite))
    return removals


def _rewrite_cog(path: Path, pieces, dataset: dict, cal: str, dtype, staging_dir: Path) -> list[tuple[Path, Path]]:
    """Write each contiguous run of ``path``'s kept bands to its own COG. The first run
    replaces ``path``; the others get names derived from it, so a rerun after a kill
    overwrites them rather than adding copies. They are published before ``path`` is
    replaced: a kill in between leaves their bands twice (the next run removes the
    copies in ``path``), never missing."""
    published = []
    for i, (bands, values) in enumerate(pieces):
        final = path if i == 0 else path.with_name(f"{path.stem}-{i}{path.suffix}")
        staged = staging_dir / final.name
        _write_run(
            [(path, band) for band in bands],
            staged,
            GRIDS[dataset["grid"]],
            dtype,
            cal,
            values,
            False,
            "zstd",
            6,
            nodata=VARIABLES[dataset["variable"]].nodata,
        )
        published.append((staged, final))
    return published[1:] + published[:1]


def _expand_extent(cal: str, time_unit: str) -> pl.Expr:
    """Each catalog row's calendar extent as the list of values it spans."""
    lo, hi = pl.col(f"{cal}_min"), pl.col(f"{cal}_max")
    if cal == "calendar_day":
        return pl.date_ranges(lo, hi, **RANGE_KWARGS[time_unit])
    return pl.int_ranges(lo, hi + 1, **RANGE_KWARGS[time_unit], dtype=DIMENSIONS[cal].dtype)


def trim_catalog(frame: pl.DataFrame, selection: Selection, time_unit: str) -> tuple[pl.DataFrame, int]:
    """``frame``'s catalog rows less ``selection``, and how many rows it changed. A row
    the selection matches goes, unless a year range leaves part of its extent, which
    becomes new contiguous-run rows."""
    selected = selection.rows(frame.columns, calendar=False)
    if selected is None:
        return frame, 0
    hit, kept = frame.filter(selected), frame.filter(~selected)
    if selection.years is None or hit.is_empty():
        return kept, hit.height
    cal = cal_for(time_unit)
    other = next(c for c in CAL_DIMS if c != cal)
    group_cols = [c for c in frame.columns if c not in EXTENT_COLS]
    left = hit.with_columns(_expand_extent(cal, time_unit).alias(cal)).explode(cal).filter(~selection.in_years(cal))
    if left.is_empty():
        return kept, hit.height
    runs = contiguous_runs(left, group_cols, cal, time_unit).with_columns(
        pl.lit(None, dtype=DIMENSIONS[other].dtype).alias(f"{other}_min"),
        pl.lit(None, dtype=DIMENSIONS[other].dtype).alias(f"{other}_max"),
        pl.lit(None, dtype=pl.Int64).alias(f"{other}_count"),
    )
    trimmed = unify_dtypes(runs).select(frame.columns).cast(frame.schema)
    changed = hit.join(trimmed, on=frame.columns, how="anti", nulls_equal=True).height
    return pl.concat([kept, trimmed]), changed


def _catalog_removal(root: Path, path: Path, selection: Selection, time_unit: str) -> Removal | None:
    frame = pl.read_parquet(path, hive_partitioning=False)
    trimmed, changed = trim_catalog(frame, selection, time_unit)
    if not changed:
        return None
    # Catalog files are small and written the way Catalog.compact_partition writes them.
    rewrite = partial(_write_catalog, trimmed, path) if trimmed.height else None
    return Removal(root, path, changed, frame.height, "catalog row", rewrite)


def _write_catalog(frame: pl.DataFrame, path: Path, staging_dir: Path) -> list[tuple[Path, Path]]:
    staged = staging_dir / path.name
    frame.write_parquet(staged)
    return [(staged, path)]


def plan(base_path, catalog_path, selection: Selection, **filters) -> list[Removal]:
    """Everything a delete of ``selection`` would change, dataset by dataset, each
    dataset's data before its catalog rows. Reads only. ``filters`` narrow it by
    ``variable``/``time_unit``/``grid``; a missing or ``None`` filter matches anything."""
    base_path, catalog_path = Path(base_path), Path(catalog_path)
    found = {
        dataset: dims
        for root in (base_path, catalog_path)
        if root.is_dir()
        for dataset, dims in datasets_under(root).items()
    }
    removals = []
    for dataset, dims in sorted(found.items()):
        if not all(filters.get(name) in (None, dims[name]) for name in DATASET_DIMS):
            continue
        data_dir, catalog_dir = base_path / dataset, catalog_path / dataset
        run_directory = _selection_dir(data_dir, selection)
        if run_directory.is_dir() and selection.whole_runs:
            removals.append(Removal(base_path, run_directory))
        elif run_directory.is_dir():
            parquet = sorted(run_directory.rglob("*.parquet"))
            removals += filter(None, (_parquet_removal(base_path, path, selection) for path in parquet))
            removals += _cog_removals(base_path, sorted(run_directory.rglob("*.tif")), selection, dims)
        mixed = (_parquet_removal(base_path, path, selection) for path in mixed_parquet_files(data_dir))
        catalog = (
            _catalog_removal(catalog_path, path, selection, dims["time_unit"])
            for path in sorted(catalog_dir.glob("*.parquet"))
        )
        removals += filter(None, mixed)
        removals += filter(None, catalog)
    return removals


def _prune_empty_parents(path: Path, root: Path) -> None:
    for directory in path.parents:
        if directory == root or not directory.is_relative_to(root) or any(directory.iterdir()):
            return
        directory.rmdir()


def apply(removals: list[Removal], echo=print) -> None:
    """Carry out a ``plan``, in its order."""
    for root in {removal.root for removal in removals}:
        staging.remove_stale(root)
    for removal in removals:
        echo(f"  {removal.describe()}")
        if removal.removed is None:
            shutil.rmtree(removal.path)
        elif removal.rewrite is None:
            removal.path.unlink()
        else:
            with staging.area(removal.root) as staging_dir:
                for staged, final in removal.rewrite(staging_dir):
                    staging.publish(staged, final)
            continue
        _prune_empty_parents(removal.path, removal.root)
