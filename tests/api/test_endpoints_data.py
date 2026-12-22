"""End-to-end tests for the data and tile endpoints through the ASGI app.

Unlike the Dataset unit tests, these go through real routing and query-string parsing, so
they cover the parameter binding that FastAPI does before a Dataset is ever built.
"""

import io
import json
from urllib.parse import parse_qs, parse_qsl, urlparse

import mercantile
import numpy as np
import polars as pl
import pytest
import rasterio as rio
from rasterio.crs import CRS
from rasterio.warp import transform
from shapely.geometry import box

from cpra.mp.data import config
from cpra.mp.data.analysis.execution import fold as fold_module
from cpra.mp.data.tabular import write_parquet
from cpra.mp.data.variables import VARIABLES
from cpra.mp.data.visualizations.time_series_line import TimeSeriesLine
from tests.api.conftest import SEDIMENT_DYNAMICS_DATA_YEARS
from tests.factories import (
    RASTER_KWARGS,
    SEDIMENT_DYNAMICS_DTYPES,
    annual_frame,
    daily_frame,
    raster_array,
    sediment_dynamics_value,
    write_grid_geometry,
    write_pmtiles,
    write_raster_crosswalk,
    write_raster_dataset,
    write_vector_crosswalk,
)

# The dataset triple, which used to be three path segments and is now three query
# parameters. Spelled twice because the two ways a request states it here cannot be mixed:
# httpx REPLACES a URL's query string when `params=` is given, so a call that passes a
# `params` dict has to carry the triple inside that dict rather than in the URL.
VECTOR = "variable=ssf&time_unit=annual&grid=ecoregion_v001"
RASTER = "variable=vct&time_unit=annual&grid=veg_grid_cell_v001"
SALINITY = "variable=sal&time_unit=daily&grid=hydro_compartment_v001"
# The morphology triple `TestSedimentDynamicsVisualization` reads: five surfaces on one
# raster grid, of which `elev` is the one a reader picked the chart from.
MORPH = "variable=elev&time_unit=annual&grid=morph_pixel_v002"
VECTOR_PARAMS = dict(parse_qsl(VECTOR))
RASTER_PARAMS = dict(parse_qsl(RASTER))
SALINITY_PARAMS = dict(parse_qsl(SALINITY))

# Float32-representable, and far enough from a .x5 tie that the rounding is unambiguous.
SALINITY_VALUES = [12.34375, 9.96875]


def _lng_lat(x, y):
    """Project an ecoregion_v001 (EPSG:26915) point to WGS84, as a `grid_cell=` value."""
    lng, lat = [c[0] for c in transform(CRS.from_epsg(26915), CRS.from_epsg(4326), [x], [y])]
    return f"{lng!s},{lat!s}"


@pytest.fixture
def vector_data(base_path, monkeypatch):
    # The catalog side-table isolation (config.CATALOG_PATH) is handled centrally by the
    # autouse `_isolated_catalog_path` fixture in tests/conftest.py -- otherwise catalog
    # rows written by one test (e.g. the ssf/ecoregion_v001/annual years this fixture
    # always uses) would leak into another test's /catalog.json assertions.
    write_parquet(annual_frame(years=(2030, 2040)), base_path=base_path)
    monkeypatch.setattr(config, "BASE_PATH", base_path)
    return base_path


@pytest.fixture
def ecoregion_geometry(geometry_path):
    """A single 1km square at ecoregion_v001 cell 1, for coordinate lookups."""
    return write_grid_geometry(geometry_path, "ecoregion_v001", [(1, box(500000, 3300000, 501000, 3301000))])


@pytest.fixture
def salinity_data(base_path, monkeypatch):
    """Two days of sal on hydro_compartment_v001, with values that rounding changes.

    ``validate=False`` because ``daily_frame`` carries three grid cell columns rather than
    the grid's full 1,657.
    """
    df = daily_frame().with_columns(
        pl.Series("1", SALINITY_VALUES, dtype=pl.Float32),
        pl.Series("2", [-0.449, 1.24], dtype=pl.Float32),
        pl.Series("3", [0.0, 0.04], dtype=pl.Float32),
    )
    write_parquet(df, base_path=base_path, validate=False, sort=False)
    monkeypatch.setattr(config, "BASE_PATH", base_path)
    return base_path


@pytest.fixture
def two_model_group_salinity_data(base_path, monkeypatch):
    """Two model groups of daily sal, the shape a `diff` over `model_group_id` needs.

    ``validate=False`` for the same reason as ``salinity_data``: three grid cell columns
    rather than the grid's full 1,657.
    """
    for model_group_id in (500, 521):
        write_parquet(
            daily_frame(model_group_id=model_group_id),
            base_path=base_path,
            validate=False,
            sort=False,
        )
    monkeypatch.setattr(config, "BASE_PATH", base_path)
    return base_path


@pytest.fixture
def raster_data(base_path, monkeypatch):
    write_raster_dataset(base_path, years=(2030,), fill_fn=lambda y: y - 2000)
    monkeypatch.setattr(config, "BASE_PATH", base_path)
    return base_path


@pytest.fixture
def categorical_vector_data(base_path, crosswalk_path, monkeypatch):
    """ssf/ecoregion_v001 with a bounded categorical value (geo_id % 3) instead of
    `annual_frame`'s default continuous `year + geo_id/100`, plus a crosswalk onto
    hydro_compartment_v001 -- the shape count_by_value needs end to end (`summarize_by` +
    `summarize_aggregate=count_by_value`), through routing and query-string parsing.
    """
    write_parquet(
        annual_frame(years=(2030,), value_fn=lambda _year, geo_id: float(geo_id % 3)),
        base_path=base_path,
    )
    monkeypatch.setattr(config, "BASE_PATH", base_path)
    write_vector_crosswalk(
        crosswalk_path,
        "ecoregion_v001",
        "hydro_compartment_v001",
        [(geo_id, 100 if geo_id <= 16 else 200, 1.0) for geo_id in range(1, 33)],
    )
    return base_path


@pytest.fixture
def categorical_raster_with_zones(base_path, crosswalk_path, monkeypatch):
    """A raster whose pixels cycle through a handful of categories, split into two zones
    -- the count_by_value counterpart to `gradient_raster_with_zones` below."""
    from cpra.mp.data.grids import GRIDS

    write_raster_dataset(base_path, years=(2030,), data_fn=lambda _year: raster_array() % 5)
    monkeypatch.setattr(config, "BASE_PATH", base_path)

    grid = GRIDS[RASTER_KWARGS["grid"]]
    zones = np.zeros((grid.height, grid.width), dtype="int32")
    zones[: grid.height // 2, :] = 1
    zones[grid.height // 2 :, :] = 2
    write_raster_crosswalk(crosswalk_path, RASTER_KWARGS["grid"], "hydro_compartment_v001", zones)
    return base_path, grid, zones


@pytest.fixture
def gradient_raster_with_zones(base_path, crosswalk_path, monkeypatch):
    """A raster whose pixels are a gradient (see `raster_array`'s no-fill case), split
    into two zones by row, for a `summarize_by`+`where`-value-conjunct conditional-count
    request -- "count pixels per compartment where value > X", end to end through the ASGI
    app rather than a unit-level `Dataset`.
    """
    from cpra.mp.data.grids import GRIDS

    write_raster_dataset(base_path, years=(2030,), data_fn=lambda _year: raster_array())
    monkeypatch.setattr(config, "BASE_PATH", base_path)

    grid = GRIDS[RASTER_KWARGS["grid"]]
    zones = np.zeros((grid.height, grid.width), dtype="int32")
    zones[: grid.height // 2, :] = 1
    zones[grid.height // 2 :, :] = 2
    write_raster_crosswalk(crosswalk_path, RASTER_KWARGS["grid"], "hydro_compartment_v001", zones)
    return base_path, grid, zones


class TestFloatPrecision:
    """A variable's `float_precision` rounds its CSV on the way out. Each test sets the
    precision it checks, so editing `variables.csv` doesn't break them.

    Checked as text rather than through `pl.read_csv`: the point is the bytes the client
    receives, and a reader would parse "12.3" and "12.3456" into indistinguishable floats.
    """

    # Data is served in long format (grid_cell/value columns) unconditionally now --
    # `unpivot` used to force this shape and is retired; no query-string equivalent is
    # needed since there's no other shape left to ask for.
    QUERY = "&select=calendar_day,grid_cell,value"

    def test_csv_values_are_rounded_to_one_decimal(self, client, salinity_data, monkeypatch):
        monkeypatch.setattr(VARIABLES["sal"], "float_precision", 1)
        response = client.get(f"/v1/data.csv?{SALINITY}{self.QUERY}")
        assert response.status_code == 200
        rows = response.text.strip().splitlines()
        assert rows[0] == "calendar_day,grid_cell,value"
        assert rows[1:4] == [
            "2030-01-01,1,12.3",
            "2030-01-01,2,-0.4",
            "2030-01-01,3,0.0",
        ]

    def test_parquet_keeps_the_stored_value(self, client, salinity_data):
        response = client.get(f"/v1/data.parquet?{SALINITY}{self.QUERY}")
        assert response.status_code == 200
        df = pl.read_parquet(io.BytesIO(response.content))
        # An integer, not "1": unpivoting a vector grid reports `grid_cell` as the cell ID.
        assert df.filter(pl.col("grid_cell") == 1)["value"].to_list() == SALINITY_VALUES

    def test_an_unrounded_variable_is_unaffected(self, client, vector_data, monkeypatch):
        """A variable with no precision has its floats written at full width."""
        monkeypatch.setattr(VARIABLES["ssf"], "float_precision", None)
        response = client.get(f"/v1/data.csv?{VECTOR}&grid_cell=1&select=value")
        assert response.status_code == 200
        assert response.text.strip().splitlines()[1:] == ["2030.01", "2040.01"]


class TestVectorData:
    def test_csv(self, client, vector_data):
        response = client.get(f"/v1/data.csv?{VECTOR}")
        assert response.status_code == 200
        df = pl.read_csv(io.BytesIO(response.content))
        assert df["calendar_year"].unique().sort().to_list() == [2030, 2040]

    def test_parquet(self, client, vector_data):
        response = client.get(f"/v1/data.parquet?{VECTOR}")
        assert response.status_code == 200
        # Long format: one row per (grid cell x calendar year), so 32 cells x 2 years.
        assert pl.read_parquet(io.BytesIO(response.content)).height == 64

    def test_ndjson(self, client, vector_data):
        response = client.get(f"/v1/data.ndjson?{VECTOR}")
        assert response.status_code == 200
        assert pl.read_ndjson(io.BytesIO(response.content)).height == 64

    def test_dimension_filter_from_the_query_string(self, client, vector_data):
        response = client.get(f"/v1/data.csv?{VECTOR}&calendar_year=2030")
        df = pl.read_csv(io.BytesIO(response.content))
        assert df["calendar_year"].unique().to_list() == [2030]
        assert df.height == 32

    def test_repeated_filter_values(self, client, vector_data):
        response = client.get(f"/v1/data.csv?{VECTOR}&calendar_year=2030&calendar_year=2040")
        df = pl.read_csv(io.BytesIO(response.content))
        assert df.height == 64
        assert set(df["calendar_year"]) == {2030, 2040}

    def test_grid_cell_selects_rows(self, client, vector_data):
        response = client.get(f"/v1/data.csv?{VECTOR}&grid_cell=1,2")
        df = pl.read_csv(io.BytesIO(response.content))
        assert sorted(df["grid_cell"].unique().to_list()) == [1, 2]

    def test_grid_cell_accepts_a_coordinate_pair(self, client, vector_data, ecoregion_geometry):
        """grid_cell= on a vector grid also accepts lat/lng, resolved via the grid's
        FlatGeoBuf geometry and reported back under the grid cell ID it resolved to."""
        label = _lng_lat(500500, 3300500)

        response = client.get(f"/v1/data.csv?{VECTOR}&grid_cell={label}")
        assert response.status_code == 200
        df = pl.read_csv(io.BytesIO(response.content))
        assert df["grid_cell"].unique().to_list() == [1]
        assert label not in df.columns

    def test_data_is_reported_in_long_format(self, client, vector_data):
        """Data is served long (grid_cell/value columns) unconditionally now -- `unpivot`
        used to request this shape and is retired."""
        response = client.get(f"/v1/data.csv?{VECTOR}&grid_cell=1")
        df = pl.read_csv(io.BytesIO(response.content))
        assert {"grid_cell", "value"} <= set(df.columns)

    def test_reports_cell_ids_for_a_coordinate_selection(self, client, vector_data, ecoregion_geometry):
        """The shape every visualization requests: long format, and still keyed by ID, so
        the caller can join it against anything else the vector grid keys that way."""
        label = _lng_lat(500500, 3300500)

        response = client.get(f"/v1/data.csv?{VECTOR}&grid_cell={label}")
        assert response.status_code == 200
        df = pl.read_csv(io.BytesIO(response.content))
        assert df["grid_cell"].unique().to_list() == [1]

    def test_coordinates_sharing_a_cell_report_it_once(self, client, vector_data, ecoregion_geometry):
        """Two coordinates in one cell describe one series — there's a single value, so
        reporting it twice under one ID would only be ambiguous."""
        first, second = _lng_lat(500400, 3300400), _lng_lat(500600, 3300600)

        response = client.get(f"/v1/data.csv?{VECTOR}&grid_cell={first},{second}&calendar_year=2030")
        assert response.status_code == 200
        df = pl.read_csv(io.BytesIO(response.content))
        assert dict(zip(df["grid_cell"], df["value"])) == {1: pytest.approx(2030.01)}

    def test_select(self, client, vector_data):
        response = client.get(f"/v1/data.csv?{VECTOR}&select=calendar_year")
        assert pl.read_csv(io.BytesIO(response.content)).columns == ["calendar_year"]

    def test_sort_descending(self, client, vector_data):
        response = client.get(f"/v1/data.csv?{VECTOR}&sort=-calendar_year")
        df = pl.read_csv(io.BytesIO(response.content))
        assert df["calendar_year"].unique(maintain_order=True).to_list() == [2040, 2030]

    def test_where_clause(self, client, vector_data):
        response = client.get(f"/v1/data.csv?{VECTOR}&where=calendar_year%20%3E%202035")
        df = pl.read_csv(io.BytesIO(response.content))
        assert df["calendar_year"].unique().to_list() == [2040]
        assert df.height == 32

    def test_tif_is_rejected_for_a_vector_grid(self, client, vector_data):
        """Still a 400, now phrased in terms of the final frame's shape rather than an
        "output type": the route types the request's frames and rejects a tabular result
        under a format that needs a raster surface.
        """
        response = client.get(f"/v1/data.tif?{VECTOR}")
        assert response.status_code == 400
        assert "needs a raster surface" in response.json()["detail"]

    def test_unknown_variable_is_rejected(self, client, vector_data):
        """A 400 rather than the old path-segment 422, and one rejection instead of two:
        the triple is sugar for `input.data.*` now, so an unknown member is caught where
        every other malformed pipeline is -- validating the `Pipeline` model, against the
        same enum that used to be attached to the path segment.
        """
        response = client.get("/v1/data.csv?variable=nope&time_unit=annual&grid=ecoregion_v001")
        assert response.status_code == 400
        assert "inputs.data.variable" in response.json()["detail"]

    def test_unknown_grid_is_rejected(self, client, vector_data):
        response = client.get("/v1/data.csv?variable=ssf&time_unit=annual&grid=nope")
        assert response.status_code == 400
        assert "inputs.data.grid" in response.json()["detail"]

    def test_missing_dataset_is_404(self, client, base_path, monkeypatch):
        monkeypatch.setattr(config, "BASE_PATH", base_path)
        response = client.get(f"/v1/data.csv?{VECTOR}")
        assert response.status_code == 404

    def test_invalid_sort_is_400(self, client, vector_data):
        response = client.get(f"/v1/data.csv?{VECTOR}&sort=nonsense")
        assert response.status_code == 400

    def test_group_by_is_retired_on_the_data_route(self, client, vector_data):
        """`group_by` is retired from the flat data route -- rejected outright
        rather than validated (it used to 400 here for lacking `group_aggregate`; now it
        400s regardless, before that check is ever reached)."""
        response = client.get(f"/v1/data.csv?{VECTOR}&group_by=calendar_year")
        assert response.status_code == 400
        assert "group_by" in response.json()["detail"]

    def test_conditional_count_is_one_request(self, client, vector_data):
        """ "Count cells where value > x" -- one `where` value conjunct +
        `group_aggregate=count` request, no separate fetch-then-filter-then-count round
        trip on the client side. Cell (year, geo) holds year + geo/100 (see
        `annual_frame`), so a threshold between the two written years isolates exactly
        one year's worth of matches.

        `group_aggregate` (like `group_by`) is retired from the flat data route
        -- this now goes through the ad-hoc `POST /v1/data.csv` pipeline route's
        `filter` + `group` steps instead, the pipeline equivalent of the same request.
        The leading `filter` names `ssf` as its own `input` (`FilterStep.input` lets a
        `filter` open a pipeline on its own; there is no default aggregate for a
        vector-to-vector `project`, so a leading identity `project` is no longer a legal
        way to do this).
        """
        pipeline = {
            "inputs": {"ssf": {"variable": "ssf", "time_unit": "annual", "grid": "ecoregion_v001"}},
            "steps": [
                {"op": "filter", "input": "ssf", "where": "value > 2035"},
                {"op": "group", "by": [], "aggregate": "count"},
            ],
            "output": {"format": "csv"},
        }
        response = client.post("/v1/data.csv", json=pipeline)
        assert response.status_code == 200, response.text
        df = pl.read_csv(io.BytesIO(response.content))
        assert df.height == 32
        assert df["value"].to_list() == [1] * 32

    def test_cliff_shaped_group_aggregate_goes_through_the_fold(self, client, base_path, monkeypatch):
        """A request shaped exactly like the memory cliff this package's `api.fold`
        module fixes -- no `group_by`, no selective filter, `group_aggregate` set, so
        the group key is `grid_cell` alone -- routed end to end through the ASGI app via
        the `POST /v1/data.csv` pipeline route's `group` step (`group_aggregate` has no
        flat spelling anymore). `TABULAR_FOLD_STEP` is monkeypatched down to 40
        so this fixture-scale dataset (50 years x 32 cells = 1,600 rows) is still forced
        through ~40 real fold chunks and merges, rather than degenerating to the
        single-chunk case every other fixture-scale test in this suite exercises.
        """
        monkeypatch.setattr(fold_module, "TABULAR_FOLD_STEP", 40)
        years = range(2000, 2050)
        write_parquet(annual_frame(years=years), base_path=base_path)
        monkeypatch.setattr(config, "BASE_PATH", base_path)

        # The leading `filter`'s `where` is vacuously true for every written row -- it
        # exists to keep this pipeline shaped like the ones the fold path sees in
        # practice, not to narrow anything, since narrowing isn't what this test is about.
        pipeline = {
            "inputs": {"ssf": {"variable": "ssf", "time_unit": "annual", "grid": "ecoregion_v001"}},
            "steps": [
                {"op": "filter", "input": "ssf", "where": "calendar_year >= 2000"},
                {"op": "group", "by": [], "aggregate": "sum"},
            ],
            "output": {"format": "csv"},
        }
        response = client.post("/v1/data.csv", json=pipeline)
        assert response.status_code == 200, response.text
        df = pl.read_csv(io.BytesIO(response.content)).sort("grid_cell")

        assert df.height == 32
        year_sum = sum(years)
        expected = [year_sum + len(years) * geo_id / 100 for geo_id in range(1, 33)]
        assert df["value"].to_list() == pytest.approx(expected, rel=1e-5)

    def test_count_by_value_per_zone_is_one_request(self, client, categorical_vector_data):
        """ "How many cells carry each distinct value per zone" -- one `project`-to-a-
        coarser-grid step with `aggregate=count_by_value`, through the `POST /v1/data.csv`
        pipeline route (`summarize_by`/`summarize_aggregate` have no flat spelling
        anymore -- `project`+`aggregate` is their pipeline equivalent).

        The output schema is `grid_cell`/`value_category`/`value`, with no
        `geographic_unit` column: `execution/project.py::_count_by_value` emits one row
        per (destination cell, distinct source value), naming the distinct value itself
        in `value_category` and putting the COUNT in `value` -- the column called `value`
        holds a count here, not a measured quantity, which is the opposite of every other
        aggregate's `value` column and easy to misread if you don't already know it.
        """
        pipeline = {
            "inputs": {"ssf": {"variable": "ssf", "time_unit": "annual", "grid": "ecoregion_v001"}},
            "steps": [
                {"op": "project", "input": "ssf", "to": "hydro_compartment_v001", "aggregate": "count_by_value"},
            ],
            "output": {"format": "csv"},
        }
        response = client.post("/v1/data.csv", json=pipeline)
        assert response.status_code == 200, response.text
        df = pl.read_csv(io.BytesIO(response.content))
        assert {"grid_cell", "value_category", "value"} <= set(df.columns)
        assert "geographic_unit" not in df.columns

        expected = {100: {}, 200: {}}
        for geo_id in range(1, 33):
            zone = 100 if geo_id <= 16 else 200
            value = float(geo_id % 3)
            expected[zone][value] = expected[zone].get(value, 0) + 1

        for zone_id, value_counts in expected.items():
            zone_df = df.filter(pl.col("grid_cell") == zone_id)
            actual = dict(zip(zone_df["value_category"].to_list(), zone_df["value"].to_list()))
            assert actual == value_counts

    def test_mixed_dimension_and_value_where_aggregating(self, client, vector_data):
        """A dimension conjunct and a value conjunct, through the `POST /v1/data.csv`
        pipeline route's `filter` + `group` steps (`group_aggregate` has no flat
        spelling anymore). `calendar_year > 2035` (a dimension conjunct) is a
        real row filter, isolating the 2040 rows; `value > 0` (a value conjunct) is
        vacuously true for every remaining cell (see `annual_frame`'s
        `year + geo_id / 100`), so `aggregate=count` should still see all 32 cells.

        The two conjuncts are spelled as two separate `filter` steps, each running at its
        own declared position in the walk, rather than one `"calendar_year > 2035 AND
        value > 0"` string -- either spelling is legal here; two steps is chosen so the
        dimension narrowing and the value narrowing are each independently visible in the
        pipeline rather than folded into one opaque predicate.
        """
        pipeline = {
            "inputs": {"ssf": {"variable": "ssf", "time_unit": "annual", "grid": "ecoregion_v001"}},
            "steps": [
                {"op": "filter", "input": "ssf", "where": "calendar_year > 2035"},
                {"op": "filter", "where": "value > 0"},
                {"op": "group", "by": [], "aggregate": "count"},
            ],
            "output": {"format": "csv"},
        }
        response = client.post("/v1/data.csv", json=pipeline)
        assert response.status_code == 200, response.text
        df = pl.read_csv(io.BytesIO(response.content))
        assert df.height == 32
        assert df["value"].to_list() == [1] * 32

    def test_mixed_dimension_and_value_where_plain(self, client, vector_data):
        """The same mixed `where` as above, but with no aggregate: the dimension
        conjunct still restricts to 2040's rows, and the value conjunct now drops (not
        masks) any row that fails it, since a plain tabular request has no aggregate
        downstream for a masked null to fall into unnoticed.
        """
        response = client.get(
            "/v1/data.csv",
            params={**VECTOR_PARAMS, "where": "calendar_year > 2035 AND value > 2040.16"},
        )
        assert response.status_code == 200
        df = pl.read_csv(io.BytesIO(response.content))
        assert df["calendar_year"].unique().to_list() == [2040]
        assert df["value"].null_count() == 0
        assert (df["value"] > 2040.16).all()
        assert df.height < 32

    def test_retired_value_where_param_is_rejected(self, client, vector_data):
        """`value_where` was retired in favor of `where` (see
        `api.reject_retired_value_where`); a request that still sends it gets a loud 400
        naming the replacement, rather than having the parameter silently ignored the way
        FastAPI/pydantic treat any other unrecognized query parameter."""
        response = client.get("/v1/data.csv", params={**VECTOR_PARAMS, "value_where": "value > 2035"})
        assert response.status_code == 400
        assert "where" in response.json()["detail"]


class TestRasterData:
    def test_tif(self, client, raster_data):
        response = client.get(f"/v1/data.tif?{RASTER}")
        assert response.status_code == 200
        assert response.headers["content-type"] == "image/tiff; application=geotiff"
        with rio.open(io.BytesIO(response.content)) as src:
            assert src.read(1)[0, 0] == 30

    def test_a_value_where_masks_failing_pixels_rather_than_dropping_them(self, client, gradient_raster_with_zones):
        """A value conjunct in `where` is meaningful on a raster grid, and what it does is
        MASK: the failing pixel becomes nodata in place, the image keeps its full shape,
        and the passing pixels keep their own values untouched
        (`execution.band_ops.mask_value_band_wide`). Pinned here because `docs/data-api.md`
        states the rule and nothing else on the flat data route exercises it -- the
        conditional-count tests below reach the same lowering through the `POST /v1/data`
        pipeline route instead.

        The gradient fixture is what makes this SELECTIVE rather than all-or-nothing: its
        pixels are `arange(height * width)`, so a threshold at the midpoint splits the
        image into exactly the two halves asserted below. A uniformly-filled raster would
        pass a "masking happened" assertion just as well as a "the whole request was
        dropped" one.
        """
        _base_path, grid, _zones = gradient_raster_with_zones
        threshold = (grid.height * grid.width) // 2

        response = client.get("/v1/data.tif", params={**RASTER_PARAMS, "where": f"value >= {threshold}"})
        assert response.status_code == 200
        with rio.open(io.BytesIO(response.content)) as src:
            band = src.read(1, masked=True)

        assert band.shape == (grid.height, grid.width)
        assert np.ma.getmaskarray(band).sum() == threshold
        assert band.compressed().min() == threshold
        assert band.compressed().max() == grid.height * grid.width - 1

    def test_a_value_where_masks_each_band_independently(self, client, two_year_raster_data):
        """The reason the lowering masks instead of filtering, made visible: a pixel's row
        is shared by every band, so dropping it would drop the pixel from the bands the
        predicate HOLDS for as well. Here 2030 is filled with 30 and 2040 with 40, so
        `value > 35` fails everywhere in one band and holds everywhere in the other -- a
        row drop would have emptied both, and masking empties exactly one.

        Asserted by band CONTENT rather than by index, since which COG lands in band 1 is
        the read's business, not this test's.
        """
        response = client.get("/v1/data.tif", params={**RASTER_PARAMS, "where": "value > 35"})
        assert response.status_code == 200
        with rio.open(io.BytesIO(response.content)) as src:
            assert src.count == 2
            bands = [src.read(i, masked=True) for i in (1, 2)]

        masked = [b for b in bands if np.ma.getmaskarray(b).all()]
        untouched = [b for b in bands if not np.ma.getmaskarray(b).any()]
        assert len(masked) == 1, "the band the predicate fails for should be entirely nodata"
        assert len(untouched) == 1, "the band the predicate holds for should be untouched"
        assert set(untouched[0].compressed().tolist()) == {40}

    def test_csv_is_rejected_for_a_raster_grid(self, client, raster_data):
        """The converse of `test_tif_is_rejected_for_a_vector_grid`, and the same 400:
        with no `grid_cell` to sample at, a raster grid's result stays band-wide, which
        has no rows to write as CSV.
        """
        response = client.get(f"/v1/data.csv?{RASTER}")
        assert response.status_code == 400
        assert "needs a tabular sink" in response.json()["detail"]

    def test_geography_makes_csv_valid(self, client, raster_data):
        """Sampling at coordinates converts raster output to tabular."""
        with rio.open(next(raster_data.rglob("*.tif"))) as src:
            from rasterio.warp import transform

            x, y = src.xy(src.height // 2, src.width // 2)
            lng, lat = [c[0] for c in transform(src.crs, "EPSG:4326", [x], [y])]

        response = client.get(f"/v1/data.csv?{RASTER}&grid_cell={lng},{lat}")
        assert response.status_code == 200
        df = pl.read_csv(io.BytesIO(response.content))
        # A raster grid_cell selection is keyed by the "lng,lat" label itself, not an ID.
        assert df["grid_cell"].to_list() == [f"{lng},{lat}"]
        assert df["value"].to_list() == [30]

    def test_grid_cell_under_tif_names_grid_cell(self, client, raster_data):
        """The converse of the test above, and the reason `validate_shapes` bothers to tell
        the two long-final-frame causes apart. The sampling that makes `data.csv` legal is
        exactly what makes `data.tif` illegal, so the generic "add a project to a raster
        grid before the sink" would be unfollowable advice here: projecting the sampled
        points back onto a grid is not what this caller asked for, and what they actually
        have to change is the `grid_cell` or the format.
        """
        with rio.open(next(raster_data.rglob("*.tif"))) as src:
            from rasterio.warp import transform

            x, y = src.xy(src.height // 2, src.width // 2)
            lng, lat = [c[0] for c in transform(src.crs, "EPSG:4326", [x], [y])]

        response = client.get(f"/v1/data.tif?{RASTER}&grid_cell={lng},{lat}")
        assert response.status_code == 400
        detail = response.json()["detail"]
        assert "grid_cell" in detail
        assert "add a project to a raster grid" not in detail

    def test_grid_cell_on_a_tile_route_names_grid_cell(self, client, raster_data):
        """The same rejection from the tile routes, which reach it the same way: `png` is a
        `RASTER_OUTPUT_FORMATS` member, so a sampled (long) frame is a 400 there too.
        """
        with rio.open(next(raster_data.rglob("*.tif"))) as src:
            from rasterio.warp import transform

            x, y = src.xy(src.height // 2, src.width // 2)
            lng, lat = [c[0] for c in transform(src.crs, "EPSG:4326", [x], [y])]

        response = client.get(f"/v1/data/0/0/0.png?{RASTER}&grid_cell={lng},{lat}")
        assert response.status_code == 400
        assert "grid_cell" in response.json()["detail"]

    def test_two_points_in_one_pixel_get_a_row_each(self, client, raster_data):
        """Two coordinates landing on the same pixel are two questions about one pixel, and
        both get answered: the single sampled row fans back out into one row per
        coordinate, each labeled with the string the caller sent. Collapsing them to one
        row would leave a caller who asked about two points unable to tell which one they
        got back.

        Compared as a SET: relabeling is a join, and a join's row order is not guaranteed
        (this assertion, written positionally, failed about half the time). A caller who
        wants a defined order asks for one -- see `test_sort_and_select_see_the_relabeled_
        grid_cell`, which is where ordering is actually pinned.
        """
        with rio.open(next(raster_data.rglob("*.tif"))) as src:
            from rasterio.warp import transform

            row, col = src.height // 2, src.width // 2
            x, y = src.xy(row, col)
            pixel_width = src.transform.a
            points = [
                [c[0] for c in transform(src.crs, "EPSG:4326", [x + dx], [y])]
                for dx in (-pixel_width / 4, pixel_width / 4)
            ]

        grid_cell = ",".join(f"{lng},{lat}" for lng, lat in points)
        response = client.get("/v1/data.csv", params={**RASTER_PARAMS, "grid_cell": grid_cell})
        assert response.status_code == 200
        df = pl.read_csv(io.BytesIO(response.content))
        assert sorted(df["grid_cell"].to_list()) == sorted(f"{lng},{lat}" for lng, lat in points)
        assert df["value"].to_list() == [30, 30]

    def test_a_point_outside_the_raster_is_an_empty_result_not_an_error(self, client, raster_data):
        """A coordinate that misses the grid's extent contributes no cell, and a query where
        every coordinate misses answers 200 with no rows -- the same convention a vector
        grid has always used for a point outside every polygon. Rejecting it instead would
        make "is there data here?" unanswerable without first knowing the extent.
        """
        with rio.open(next(raster_data.rglob("*.tif"))) as src:
            from rasterio.warp import transform

            minx, miny, maxx, _maxy = src.bounds
            lng, lat = [c[0] for c in transform(src.crs, "EPSG:4326", [(minx + maxx) / 2], [miny - 10_000])]

        response = client.get("/v1/data.csv", params={**RASTER_PARAMS, "grid_cell": f"{lng},{lat}"})
        assert response.status_code == 200
        df = pl.read_csv(io.BytesIO(response.content))
        assert df.height == 0

    def test_sort_and_select_see_the_relabeled_grid_cell(self, client, raster_data):
        """`sort`/`select` name `grid_cell` and get the coordinate strings, not the integer
        IDs the filter ran on: the relabeling happens before output shaping, so what the
        caller sorts and selects by is what the caller receives. Sorting after relabeling
        also means the order is the labels' own (lexicographic, since they are strings),
        not the pixel-ID order the caller never sees.
        """
        with rio.open(next(raster_data.rglob("*.tif"))) as src:
            from rasterio.warp import transform

            points = [
                [c[0] for c in transform(src.crs, "EPSG:4326", [x], [y])] for x, y in (src.xy(10, 20), src.xy(5, 5))
            ]

        grid_cell = ",".join(f"{lng},{lat}" for lng, lat in points)
        response = client.get(
            "/v1/data.csv",
            params={**RASTER_PARAMS, "grid_cell": grid_cell, "sort": "grid_cell", "select": "grid_cell,value"},
        )
        assert response.status_code == 200
        df = pl.read_csv(io.BytesIO(response.content))
        assert df.columns == ["grid_cell", "value"]
        labels = [f"{lng},{lat}" for lng, lat in points]
        assert df["grid_cell"].to_list() == sorted(labels)

    def test_tabular_compression_is_rejected_for_tif(self, client, raster_data):
        response = client.get(f"/v1/data.tif?{RASTER}&compression_algorithm=gzip")
        assert response.status_code == 400

    def test_missing_dataset_is_404(self, client, base_path, monkeypatch):
        monkeypatch.setattr(config, "BASE_PATH", base_path)
        assert client.get(f"/v1/data.tif?{RASTER}").status_code == 404

    def test_conditional_count_per_zone_is_one_request(self, client, gradient_raster_with_zones):
        """ "Count pixels per compartment where value > X" expressed as one
        `POST /v1/data.csv` pipeline request: a LEADING `filter` step
        (naming its `input` explicitly, since it is step 1 -- see `FilterStep.input`'s
        docstring) followed by a `project`-to-a-coarser-grid step with `aggregate=count`.
        `summarize_by`/`summarize_aggregate` have no flat spelling any more, so this goes
        through the pipeline route's `project` step rather than the plain data route.

        The filter is declared exactly where it executes: each step runs at its own
        position in the walk, with no reordering, so a `filter` declared BEFORE the
        `project` genuinely narrows the raw pixels first, and a `filter` declared AFTER
        it would instead test the zonal counts the `project` produced -- a different,
        and here wrong, question. Declaring the filter first is therefore not just a
        style choice; it is what makes "pixel-level threshold, not a post-count one" the
        actual behavior, not a fact the reader has to already know about the engine to
        get the right answer.

        The predicate is `value > threshold`, not `vct > threshold`: a raw (unprojected)
        input's measured column is always named `value` in this engine, never the
        variable's own name.
        """
        _base_path, _grid, zones = gradient_raster_with_zones
        gradient = raster_array()
        threshold = 100_000

        pipeline = {
            "inputs": {"vct": {"variable": "vct", "time_unit": "annual", "grid": "veg_grid_cell_v001"}},
            "steps": [
                {"op": "filter", "input": "vct", "where": f"value > {threshold}"},
                {"op": "project", "to": "hydro_compartment_v001", "aggregate": "count"},
            ],
            "output": {"format": "csv"},
        }
        response = client.post("/v1/data.csv", json=pipeline)
        assert response.status_code == 200, response.text
        df = pl.read_csv(io.BytesIO(response.content))
        for zone_id in (1, 2):
            expected = int((gradient[zones == zone_id] > threshold).sum())
            actual = df.filter(pl.col("grid_cell") == zone_id)["value"][0]
            assert actual == expected

    def test_count_by_value_per_zone_is_one_request(self, client, categorical_raster_with_zones):
        """ "How many pixels of each land-type value per hydro compartment" -- one
        `project`-to-a-coarser-grid step with `aggregate=count_by_value`, through the
        `POST /v1/data.csv` pipeline route (`summarize_by`/`summarize_aggregate` are
        retired flat-query parameters with no pipeline-step equivalent by that name --
        this test exercises their `project`/`aggregate` replacement instead).

        The output schema is `grid_cell`/`value_category`/`value`, with no
        `geographic_unit` column: `execution/project.py::_count_by_value` emits one row
        per (destination cell, distinct source value), naming the distinct value itself
        in `value_category` and putting the COUNT in `value` -- the column called `value`
        holds a count here, not a measured quantity, which is the opposite of every other
        aggregate's `value` column and easy to misread if you don't already know it.
        """
        _base_path, _grid, zones = categorical_raster_with_zones
        categories = raster_array() % 5

        pipeline = {
            "inputs": {"vct": {"variable": "vct", "time_unit": "annual", "grid": "veg_grid_cell_v001"}},
            "steps": [
                {"op": "project", "input": "vct", "to": "hydro_compartment_v001", "aggregate": "count_by_value"},
            ],
            "output": {"format": "csv"},
        }
        response = client.post("/v1/data.csv", json=pipeline)
        assert response.status_code == 200, response.text
        df = pl.read_csv(io.BytesIO(response.content))
        assert {"grid_cell", "value_category", "value"} <= set(df.columns)
        assert "geographic_unit" not in df.columns

        for zone_id in (1, 2):
            values, counts = np.unique(categories[zones == zone_id], return_counts=True)
            expected = dict(zip(values.tolist(), counts.tolist()))
            zone_df = df.filter(pl.col("grid_cell") == zone_id)
            actual = dict(zip(zone_df["value_category"].to_list(), zone_df["value"].to_list()))
            assert actual == expected


class TestRasterTiles:
    def _tile(self, raster_data, zoom=8):
        with rio.open(next(raster_data.rglob("*.tif"))) as src:
            from rasterio.warp import transform_bounds

            west, south, east, north = transform_bounds(src.crs, "EPSG:4326", *src.bounds)
        return mercantile.tile((west + east) / 2, (south + north) / 2, zoom)

    def test_png(self, client, raster_data):
        tile = self._tile(raster_data)
        response = client.get(f"/v1/data/{tile.z}/{tile.x}/{tile.y}.png?{RASTER}")
        assert response.status_code == 200
        assert response.headers["content-type"] == "image/png"
        assert response.content[:8] == b"\x89PNG\r\n\x1a\n"

    def test_jpg(self, client, raster_data):
        tile = self._tile(raster_data)
        response = client.get(f"/v1/data/{tile.z}/{tile.x}/{tile.y}.jpg?{RASTER}")
        assert response.status_code == 200
        assert response.headers["content-type"] == "image/jpeg"

    def test_tile_outside_the_dataset_is_204(self, client, raster_data):
        """A tile whose footprint misses the raster entirely has nothing to show, which is
        a bodiless 204 -- the same answer the `pbf` route has always given its own miss.
        It was a 404 carrying a blank encoded image (`sink.empty_tile`, now deleted); see
        `tests/api/test_analysis_boundary_module.py::...test_png_tile_miss_is_a_bodiless_204`
        for why the body, not the status, was what that was really about.
        """
        response = client.get(f"/v1/data/2/0/0.png?{RASTER}")
        assert response.status_code == 204
        assert response.content == b""

    def test_unknown_tile_format_is_422(self, client, raster_data):
        tile = self._tile(raster_data)
        response = client.get(f"/v1/data/{tile.z}/{tile.x}/{tile.y}.gif?{RASTER}")
        assert response.status_code == 422

    def test_multiband_tile_is_400(self, client, base_path, monkeypatch):
        """A tile that OVERLAPS the data, deliberately: the band-count rejection now
        happens at render time (`execution.sink.render_tile`), after the read, rather than
        as an up-front validation of the band metadata alone. A tile whose footprint
        misses the raster entirely has no bands to count and answers 204 (nothing to show)
        before the two-band condition is ever reached -- so asking for a disjoint tile, as
        this test once did, would no longer exercise the rule it names.
        """
        write_raster_dataset(base_path, years=(2030, 2040), fill_fn=lambda y: y - 2000)
        monkeypatch.setattr(config, "BASE_PATH", base_path)
        tile = self._tile(base_path)
        response = client.get(f"/v1/data/{tile.z}/{tile.x}/{tile.y}.png?{RASTER}")
        assert response.status_code == 400
        assert "2 bands reached the tile sink" in response.json()["detail"]

    def test_color_map_is_accepted(self, client, raster_data):
        tile = self._tile(raster_data)
        response = client.get(f"/v1/data/{tile.z}/{tile.x}/{tile.y}.png?{RASTER}&color_map=lnd_type")
        assert response.status_code == 200


@pytest.fixture
def two_year_raster_data(base_path, monkeypatch):
    """Two COGs (2030 filled with 30, 2040 with 40), for band-weighting requests."""
    write_raster_dataset(base_path, years=(2030, 2040), fill_fn=lambda y: y - 2000)
    monkeypatch.setattr(config, "BASE_PATH", base_path)
    return base_path


class TestRetiredParams:
    """Every flat analysis parameter this class used to name (the indexed
    `calculate.N.expression`/`calculate.N.where` query parameters, plus `negate`/
    `multiply10`/`multiply100`/`group_aggregate`/`summarize_by`/`summarize_aggregate`/
    `summarize_grid_cell`/`unpivot`) is retired from the HTTP surface -- see
    `api.reject_retired_params`/`api._RETIRED_PARAMS`. What used to be end-to-end
    functional coverage of the indexed `calculate.N.*` encoding and the legacy
    negate/multiply sugar (weighted sums, band selection, tile rendering, the
    mixing-rejection rule) moved to `tests/api/test_pipeline_exec.py`'s
    `TestCalculateStepEndToEnd`, which exercises the same functionality through the
    `calculate`/`group` pipeline steps that are its only surviving spelling. What
    remains here is one rejection test per retired name -- proving each one 400s with a
    detail message naming its pipeline replacement, rather than being silently ignored
    the way FastAPI/pydantic treat any other unrecognized query parameter. (`group_by`
    and `value_where` have their own rejection tests in `TestVectorData` above.)
    """

    def test_negate_is_retired(self, client, vector_data):
        response = client.get("/v1/data.csv", params={**VECTOR_PARAMS, "negate": "calendar_year = 2030"})
        assert response.status_code == 400
        assert "negate" in response.json()["detail"]

    def test_multiply10_is_retired(self, client, vector_data):
        response = client.get("/v1/data.csv", params={**VECTOR_PARAMS, "multiply10": "calendar_year = 2030"})
        assert response.status_code == 400
        assert "multiply10" in response.json()["detail"]

    def test_multiply100_is_retired(self, client, vector_data):
        response = client.get("/v1/data.csv", params={**VECTOR_PARAMS, "multiply100": "calendar_year = 2030"})
        assert response.status_code == 400
        assert "multiply100" in response.json()["detail"]

    def test_group_aggregate_is_retired(self, client, vector_data):
        response = client.get("/v1/data.csv", params={**VECTOR_PARAMS, "group_aggregate": "sum"})
        assert response.status_code == 400
        assert "group_aggregate" in response.json()["detail"]

    def test_summarize_by_is_retired(self, client, vector_data):
        response = client.get("/v1/data.csv", params={**VECTOR_PARAMS, "summarize_by": "hydro_compartment_v001"})
        assert response.status_code == 400
        assert "summarize_by" in response.json()["detail"]

    def test_summarize_aggregate_is_retired(self, client, vector_data):
        response = client.get("/v1/data.csv", params={**VECTOR_PARAMS, "summarize_aggregate": "sum"})
        assert response.status_code == 400
        assert "summarize_aggregate" in response.json()["detail"]

    def test_summarize_grid_cell_is_retired(self, client, vector_data):
        response = client.get("/v1/data.csv", params={**VECTOR_PARAMS, "summarize_grid_cell": "1"})
        assert response.status_code == 400
        assert "summarize_grid_cell" in response.json()["detail"]

    def test_unpivot_is_retired(self, client, vector_data):
        response = client.get("/v1/data.csv", params={**VECTOR_PARAMS, "unpivot": "true"})
        assert response.status_code == 400
        assert "unpivot" in response.json()["detail"]

    def test_bare_calculate_parameter_is_retired(self, client, vector_data):
        response = client.get("/v1/data.csv", params={**VECTOR_PARAMS, "calculate": "value * 2"})
        assert response.status_code == 400
        assert "calculate" in response.json()["detail"]

    def test_indexed_calculate_parameters_are_retired(self, client, vector_data):
        response = client.get(
            "/v1/data.csv",
            params={
                **VECTOR_PARAMS,
                "calculate.1.expression": "value * 0.5",
                "calculate.1.where": "calendar_year = 2030",
            },
        )
        assert response.status_code == 400
        assert "calculate" in response.json()["detail"]

    def test_retired_params_are_rejected_on_the_tile_route_too(self, client, raster_data):
        """`reject_retired_params` is wired onto the tile/visualization routes as well as
        the flat data route (see `api.get_model_tile`/`get_vector_tile`); spot-checked
        here on `.tif` rather than repeated per retired name."""
        response = client.get("/v1/data/8/0/0.png", params={**RASTER_PARAMS, "group_aggregate": "sum"})
        assert response.status_code == 400
        assert "group_aggregate" in response.json()["detail"]


class TestVectorTiles:
    def test_serves_a_tile(self, client, vector_data, tiles_path):
        tile = mercantile.Tile(x=1, y=2, z=3)
        write_pmtiles(tiles_path, "ecoregion_v001", tile, [1, 2])

        response = client.get(f"/v1/data/{tile.z}/{tile.x}/{tile.y}.pbf?{VECTOR}&calendar_year=2030")
        assert response.status_code == 200
        assert response.headers["content-type"] == "application/vnd.mapbox-vector-tile"

    def test_missing_pmtiles_file_is_204(self, client, vector_data, tiles_path):
        """A bodiless 204, not the old 404-with-a-JSON-body: an MVT client already reads
        a 204 as "empty tile", and this route cannot distinguish "this grid has no
        PMTiles archive" from "this tile has no features" anyway -- both are the same
        answer to a client. There is only one tile route now, so what used to be two
        separate decisions -- this one and the named-analysis tile route's -- is one.
        """
        response = client.get(f"/v1/data/3/1/2.pbf?{VECTOR}")
        assert response.status_code == 204
        assert response.content == b""

    def test_raster_grid_is_400(self, client, raster_data, tiles_path):
        """Still a 400: a raster grid with no `grid_cell` leaves a band-wide final frame,
        which has no rows to inject into a vector tile's features.

        Rejected by `validate_shapes`'s `pbf` rule rather than by its "needs a tabular
        sink" one, now that the route states `pbf` as the pipeline's real `output.format`.
        The `pbf` rule covers both halves of what a vector tile needs -- long shape AND a
        vector grid -- which is why it is tested for even in this shape-only case: a
        message telling this caller to "add a spatial filter" would produce a long frame
        that is still on a raster grid, and still rejected.
        """
        response = client.get(f"/v1/data/3/1/2.pbf?{RASTER}")
        assert response.status_code == 400
        assert "not a long frame on a vector grid" in response.json()["detail"]

    def test_the_data_tile_route_serves_pbf_too(self, client, vector_data, tiles_path):
        """`.pbf` under `/data/{z}/{x}/{y}.{format}` -- the raster tile route's path --
        answers identically to the `/tiles/...pbf` path above.

        Not a new URL so much as a consequence of `pbf` becoming a `TileFormat` member:
        `{format}` matches it now, and a route that matched it while still handing it to
        the RASTER renderer would answer a 500 for what is an entirely well-formed request.
        The two paths are aliases until the route consolidation removes one.
        """
        tile = mercantile.Tile(x=1, y=2, z=3)
        write_pmtiles(tiles_path, "ecoregion_v001", tile, [1, 2])

        response = client.get(f"/v1/data/{tile.z}/{tile.x}/{tile.y}.pbf?{VECTOR}&calendar_year=2030")
        assert response.status_code == 200
        assert response.headers["content-type"] == "application/vnd.mapbox-vector-tile"


class TestCatalogEndpoint:
    """`/v1/catalog.json` against the same tabular fixture the data routes above use --
    the dataset is named by the same `variable=`/`time_unit=`/`grid=` parameters rather
    than by a path triple of its own. See tests/api/test_catalog_endpoints.py for the
    route's own coverage (the `output` half, analyses, the 404s)."""

    def test_returns_choices_results_exact_and_output(self, client, vector_data):
        response = client.get(f"/v1/catalog.json?{VECTOR}")
        assert response.status_code == 200
        body = response.json()
        assert set(body) == {"choices", "results", "exact", "output"}

    def test_reports_available_years(self, client, vector_data):
        """2030 and 2040 are ten apart, so an annual series reports them separately."""
        body = client.get(f"/v1/catalog.json?{VECTOR}").json()
        assert body["choices"]["calendar_year"] == [2030, 2040]

    def test_contiguous_years_are_compressed_into_a_range(self, client, base_path, monkeypatch):
        write_parquet(annual_frame(years=(2030, 2031, 2032)), base_path=base_path)
        monkeypatch.setattr(config, "BASE_PATH", base_path)
        body = client.get(f"/v1/catalog.json?{VECTOR}").json()
        assert body["choices"]["calendar_year"] == [[2030, 2032]]

    def test_selection_is_reflected_in_results(self, client, vector_data):
        body = client.get(f"/v1/catalog.json?{VECTOR}&calendar_year=2040").json()
        assert body["results"]["calendar_year"] == [2040]

    def test_unavailable_selection_is_inexact(self, client, vector_data):
        body = client.get(f"/v1/catalog.json?{VECTOR}&calendar_year=1999").json()
        assert body["exact"] is False

    def test_output_reports_the_vector_grid(self, client, vector_data):
        output = client.get(f"/v1/catalog.json?{VECTOR}").json()["output"]
        assert output["grid"] == "ecoregion_v001"
        assert output["grid_type"] == "vector"
        assert output["time_column"] == "calendar_year"


class TestVisualizationEndpoints:
    def test_dataset_visualization_returns_a_vega_spec(self, client, vector_data):
        response = client.get(f"/v1/visualizations/time-series-line.json?{VECTOR}&grid_cell=1&calendar_year=2030")
        assert response.status_code == 200
        assert "$schema" in response.json()

    def test_dataset_visualization_accepts_coordinates_on_a_vector_grid(self, client, vector_data, ecoregion_geometry):
        """The spec has to describe the data.csv it points at, which reports the resolved
        cell ID however the caller selected it — a number, whatever the request looked
        like. The coordinate survives only as a label."""
        label = _lng_lat(500500, 3300500)
        response = client.get(f"/v1/visualizations/time-series-line.json?{VECTOR}&grid_cell={label}&calendar_year=2030")
        assert response.status_code == 200
        spec = response.json()
        assert label.replace(",", ", ") in json.dumps(spec)
        assert spec["data"]["format"]["parse"] == {
            "value": "number",
            "grid_cell": "number",
            "calendar_year": "number",
        }

    def test_time_series_line_labels_a_coordinate_with_its_grid_cell(self, client, vector_data, ecoregion_geometry):
        """The legend and tooltips report the cell the coordinate resolved to, since that's
        what the values describe, while the data stays keyed by the coordinate itself. Only
        the legend repeats the coordinate — a tooltip row has no width to spare."""
        label = _lng_lat(500500, 3300500)
        response = client.get(f"/v1/visualizations/time-series-line.json?{VECTOR}&grid_cell={label}&calendar_year=2030")
        assert response.status_code == 200
        spec = response.json()

        display = f"1 ({label.replace(',', ', ')})"
        line = spec["layer"][0]
        assert line["encoding"]["color"]["field"] == "grid_cell_label"
        assert line["encoding"]["color"]["scale"]["domain"] == [display]
        # The lookup that puts that label on each row is keyed by the API's own value.
        lookup = line["transform"][-1]
        assert lookup["lookup"] == "grid_cell"
        assert spec["datasets"][lookup["from"]["data"]["name"]] == [
            {"grid_cell_label_idx": 0, "grid_cell": 1, "grid_cell_label": display}
        ]
        tooltips = spec["layer"][2]["encoding"]["tooltip"]
        assert [t["title"] for t in tooltips[1:]] == ["1: "]

    def test_time_series_line_names_series_by_their_pin_labels(self, client, vector_data, ecoregion_geometry):
        label = _lng_lat(500500, 3300500)
        response = client.get(
            f"/v1/visualizations/time-series-line.json?{VECTOR}&grid_cell={label}&grid_cell_label=A&calendar_year=2030"
        )
        assert response.status_code == 200
        spec = response.json()
        assert spec["layer"][0]["encoding"]["color"]["scale"]["domain"] == [f"A · 1 ({label.replace(',', ', ')})"]
        assert "grid_cell_label" not in spec["data"]["url"]

    @pytest.mark.parametrize("name", ["map", "stacked-bar", "time-series-line"])
    def test_every_dataset_visualization_accepts_coordinates(self, client, vector_data, ecoregion_geometry, name):
        label = _lng_lat(500500, 3300500)
        response = client.get(f"/v1/visualizations/{name}.json?{VECTOR}&grid_cell={label}&calendar_year=2030")
        assert response.status_code == 200

    def test_dataset_visualization_parses_grid_cell_ids_as_numbers(self, client, vector_data):
        response = client.get(f"/v1/visualizations/time-series-line.json?{VECTOR}&grid_cell=1")
        assert response.json()["data"]["format"]["parse"]["grid_cell"] == "number"

    def test_unknown_visualization_is_404(self, client, vector_data):
        response = client.get(f"/v1/visualizations/nope.json?{VECTOR}")
        assert response.status_code == 404

    def test_a_chart_over_a_collapsed_time_column_is_400(self, client, vector_data):
        """`DatasetVisualization.validate_time_axis` through the route. A `diff` over
        `calendar_year` returns one value per grid cell with no year column, so the chart's
        own time transform would read a field the data URL does not carry -- and did, coming
        back 200 with an empty plot on it, because `get_data_uri` drops a collapsed dimension
        from `select` and nothing downstream objected."""
        response = client.get(
            f"/v1/visualizations/time-series-line.json?{VECTOR}&grid_cell=1"
            "&analysis=diff&dimension=calendar_year&order=asc&calendar_year=2030&calendar_year=2040"
        )
        assert response.status_code == 400
        assert "collapses calendar_year" in response.json()["detail"]

    def test_a_chart_over_lnd_chng_draws_a_year_axis(self, client, vector_data):
        """The reported URL, and it is a 200 now. It was a 400 twice over: `lnd_chng`
        required exactly one comparison year and the portal's chart URL sends none (a chart
        names geographies, and `getSpecUrl` passes `includeTimeDimension: !geographies`), so
        the caller was told to supply a year -- for an analysis that then folded the year
        away, leaving a time axis with nothing to plot.

        Both halves are gone. No selected year means every year, each compared against the
        derived baseline, one row apiece; so `calendar_year` survives into the result and is
        in the data URL's `select` rather than dropped from it as a collapsed dimension."""
        response = client.get(
            f"/v1/visualizations/time-series-line.json?{VECTOR}&grid_cell=1&analysis=lnd_chng&model_group_id=705"
        )
        assert response.status_code == 200
        assert "calendar_year" in response.json()["data"]["url"]

    def test_the_map_draws_a_collapsed_time_column(self, client, vector_data):
        """The visualization the error above sends readers to: `Meta.time_axis = False`."""
        response = client.get(
            f"/v1/visualizations/map.json?{VECTOR}&grid_cell=1"
            "&analysis=diff&dimension=calendar_year&order=asc&calendar_year=2030&calendar_year=2040"
        )
        assert response.status_code == 200

    def test_a_species_chart_of_another_variable_is_400(self, client, vector_data):
        """`SpeciesStackedBar.validate`. The chart is a breakdown of `veg_species`'s species
        and every property on it dereferenced the presentation variable unchecked, so an
        analysis that fixes its own inputs -- which has no single variable -- crashed the
        route with an `AttributeError` for what is an ordinary bad request. The catalog says
        which variable it draws (`Meta.variables`) and the portal's picker honors it, but the
        route is public."""
        response = client.get(f"/v1/visualizations/species-stacked-bar.json?{VECTOR}&grid_cell=1")
        assert response.status_code == 400
        assert "can only draw 'veg_species'" in response.json()["detail"]

    def test_a_dataset_visualization_still_needs_something_to_draw(self, client, vector_data):
        """The half of the old two-route split that survives, and it survives as a fact about
        the REQUEST rather than about which URL it arrived on: no dataset, no analysis and no
        dotted inputs is nothing to resolve, which `decode_request` rejects.
        """
        response = client.get("/v1/visualizations/time-series-line.json?grid_cell=1")
        assert response.status_code == 400


class TestSedimentDynamicsVisualization:
    """The one chart whose analysis is IMPLIED, through the one spec route.

    `SedimentDynamics` used to be the only visualization that built its own data sources --
    five `/v1/data.csv` URLs, one per variable, joined back together in the browser. It is
    an ordinary `DatasetVisualization` over one source now, and the stacking is the
    `sediment_dynamics` named analysis (`tests/api/test_analyses_registry.py` covers that
    analysis on its own). What is left to pin HERE is the wiring between the two: that a
    client which names only the chart gets the analysis anyway, that the URL the spec emits
    describes the request that produced it, and that the URL actually comes back stacked.

    The triple is a morphology one because the analysis reads five morphology surfaces off
    the caller's `grid`/`time_unit`; `variable=elev` is the dataset a reader would have been
    looking at when they picked the chart, and the analysis reads all five regardless.
    `grid_cell` is a coordinate because `morph_pixel_v002` is a raster grid, which takes no
    IDs.
    """

    # The shrunk `morph_pixel_v002` is 2x4 over the real grid's bounds, and this point --
    # the same one the vector tests project -- lands in its first pixel. A pixel's row-major
    # cell id IS its index into the flat sequences `sediment_dynamics_value` is written
    # against, so this is the pixel whose values the round trip below asserts.
    PIXEL = 0

    @classmethod
    def _spec(cls, client, query=""):
        response = client.get(
            f"/v1/visualizations/sediment-dynamics.json?{MORPH}&grid_cell={_lng_lat(500500, 3300500)}{query}"
        )
        assert response.status_code == 200, response.text
        return response.json()

    @staticmethod
    def _layers(spec):
        """Every leaf layer of a nested `alt.layer(...)` spec, flattened."""
        pending, leaves = list(spec.get("layer", [])), []
        while pending:
            layer = pending.pop()
            pending.extend(layer.get("layer", [])) if "layer" in layer else leaves.append(layer)
        return leaves

    def test_the_analysis_is_implied_by_the_chart(self, client, sediment_dynamics_data):
        """No `analysis=` in the request; the chart declares it (`Meta.analysis`) and the
        route applies it through `DatasetVisualization.request_items` before it decodes. A
        client that picked "Sediment Dynamics" from a menu has said everything it needs to.
        """
        query = parse_qs(urlparse(self._spec(client)["data"]["url"]).query)
        assert query["analysis"] == ["sediment_dynamics"]

    def test_the_data_url_carries_the_callers_own_triple(self, client, sediment_dynamics_data):
        """`dataset_params`, not the output descriptor's triple. This result is FOLDED, so
        `descriptor.variable` is `None` for it -- emitting the output triple put a literal
        `variable=None` on the URL, which is a 400 on the route it points at.
        """
        query = parse_qs(urlparse(self._spec(client)["data"]["url"]).query)
        assert query["variable"] == ["elev"]
        assert query["time_unit"] == ["annual"]
        assert query["grid"] == ["morph_pixel_v002"]

    def test_the_folded_label_column_is_selected_back(self, client, sediment_dynamics_data):
        """Without `variable` in `select` the five surfaces arrive as five unlabelled values
        per year and every layer's own filter matches nothing. The column is named by the
        descriptor's `folded_into`, not assumed."""
        query = parse_qs(urlparse(self._spec(client)["data"]["url"]).query)
        assert "variable" in query["select"][0].split(",")

    def test_the_chart_reads_one_source(self, client, sediment_dynamics_data):
        """Five requests became one. The inline `datasets` entry the land-type legend looks
        up is not a source in this sense -- it is a constant table in the spec -- so what is
        counted is URLs."""
        spec = self._spec(client)
        assert "url" in spec["data"]
        assert [layer for layer in self._layers(spec) if "data" in layer] == []

    def test_the_emitted_url_comes_back_stacked(self, client, sediment_dynamics_data):
        """The round trip `TestChartDataUrlIsFetchable` makes for the difference charts: the
        spec's own `data.url`, fetched, with every value checked against what the fixture
        wrote at that pixel. Five variables x two years is ten rows, each carrying its own
        variable's own number -- a chart drawn over a source that stacked one operand five
        times would pass every shape assertion above and be wrong here.
        """
        response = client.get(self._spec(client)["data"]["url"])
        assert response.status_code == 200, response.text
        rows = pl.read_csv(io.BytesIO(response.content))
        assert dict(zip(zip(rows["variable"], rows["calendar_year"]), rows["value"])) == {
            (variable, year): pytest.approx(sediment_dynamics_value(variable, year, self.PIXEL))
            for variable in SEDIMENT_DYNAMICS_DTYPES
            for year in SEDIMENT_DYNAMICS_DATA_YEARS
        }

    def test_elev_is_scaled_into_metres_before_the_tooltip_pivots(self, client, sediment_dynamics_data):
        """One source has one `value` column, so `display_scale_factor` cannot be applied per
        source the way it is for an unfolded chart -- it is a conditional `transform_calculate`
        on the label column instead, and `elev` (NAVD88 millimetres) is the only variable that
        needs one today.

        The ORDER is the point: the hover tooltip's `pivot` runs after that calculate, which
        is what fixes the wrong `elev` the old five-source lookup chain showed. A pivot first
        would move the raw value into a field the calculate no longer names.
        """
        rule = next(
            layer
            for layer in self._layers(self._spec(client))
            if any("pivot" in transform for transform in layer.get("transform", []))
        )
        kinds = [next(iter(transform)) for transform in rule["transform"]]
        scale = next(transform for transform in rule["transform"] if transform.get("as") == "value")
        assert "datum.variable === 'elev' ? datum.value / 1000" in scale["calculate"]
        assert kinds.index("pivot") > kinds.index("calculate")
        assert [tip["field"] for tip in rule["encoding"]["tooltip"]] == [
            "calendar_year",
            "lnd_type",
            "elev",
            "inun",
            "test_mnrl_accr",
            "test_org_accr",
        ]

    def test_without_a_pixel_the_chart_says_so(self, client, sediment_dynamics_data):
        """`max_grid_cells = 1` is not merely this chart's narrowing: the spatial filter is
        what lowers the joined band-wide frame so the fold can run. The analysis's own
        message reaches the spec route unchanged.
        """
        response = client.get(f"/v1/visualizations/sediment-dynamics.json?{MORPH}")
        assert response.status_code == 400
        assert "grid_cell=" in response.json()["detail"]

    def test_a_coordinate_pixel_survives_the_probe_pass(self, client, sediment_dynamics_data):
        """The decoder resolves a coordinate-valued `grid_cell` in two passes, and the first
        one cannot know the pixel yet -- it exists to learn which grid to resolve against.
        It therefore stands a placeholder conjunct in (`PROBE_GRID_CELL_WHERE`) rather than
        assembling a pipeline with no spatial conjunct at all: this analysis's `unpivot` is
        long-only, so a probe that dropped the pixel rejected a request that named one.

        The 200s above all go through this; this is the case stated on its own, with the
        resolved pixel visible in the result, because it is a decoder property and not a
        chart one.
        """
        spec = self._spec(client)
        response = client.get(spec["data"]["url"])
        assert response.status_code == 200, response.text
        grid_cells = set(pl.read_csv(io.BytesIO(response.content))["grid_cell"])
        assert grid_cells == {_lng_lat(500500, 3300500)}


class TestMapAnalysisTileRouting:
    """What `Map._tile_url_template` emits once `analysis=` is selected.

    The four tile routes this used to choose between (plain/analysis x vector/raster) are
    one route, so the ROUTE is no longer where the analysis is stated -- `analysis=diff` is
    a query parameter on `/v1/data/{z}/{x}/{y}.{format}` like every other part of the
    request, and what these pin is that it, and the analysis's own parameters, survive the
    round trip into the emitted URL at all. There is no forwarding allowlist behind that
    any more: the tile route runs the same partition this spec route does, so the only
    category that needs subtracting is the render options.

    These go through the real ASGI app and the real `ANALYSES` registry (unlike
    `test_analyses_endpoints.py`'s fake-registry route tests), inspecting the `map.json`
    style spec's `sources.data.tiles[0]` URL, the same thing a MapLibre client would fetch.
    """

    def test_raster_map_states_the_analysis_on_the_one_tile_route(self, client, two_year_raster_data):
        response = client.get(
            f"/v1/visualizations/map.json?{RASTER}"
            "&analysis=diff&dimension=calendar_year&order=asc"
            "&calendar_year=2030&calendar_year=2040"
        )
        assert response.status_code == 200
        tile_url = response.json()["sources"]["data"]["tiles"][0]
        assert "/v1/data/{z}/{x}/{y}.png" in tile_url
        assert "analysis=diff" in tile_url
        assert "dimension=calendar_year" in tile_url
        assert "order=asc" in tile_url
        assert "calendar_year=2030" in tile_url
        assert "calendar_year=2040" in tile_url

    def test_raster_map_without_an_analysis_uses_the_same_route_and_says_no_analysis(
        self, client, two_year_raster_data
    ):
        response = client.get(f"/v1/visualizations/map.json?{RASTER}&calendar_year=2030")
        assert response.status_code == 200
        tile_url = response.json()["sources"]["data"]["tiles"][0]
        assert "/v1/data/{z}/{x}/{y}.png" in tile_url
        assert "analysis=" not in tile_url

    def test_vector_map_states_the_analysis_on_the_same_route_with_a_pbf_extension(self, client, vector_data):
        """The one thing that still distinguishes a vector tile from a raster one: the
        format extension. It used to be a different route with a different path shape.
        """
        response = client.get(
            f"/v1/visualizations/map.json?{VECTOR}"
            "&analysis=diff&dimension=calendar_year&order=asc"
            "&calendar_year=2030&calendar_year=2040"
        )
        assert response.status_code == 200
        tile_url = response.json()["sources"]["data"]["tiles"][0]
        assert "/v1/data/{z}/{x}/{y}.pbf" in tile_url
        assert "analysis=diff" in tile_url
        assert "dimension=calendar_year" in tile_url
        assert "order=asc" in tile_url

    def test_vector_map_over_a_date_dimension(self, client, salinity_data):
        """Regression, reported from the live portal: a difference map over `calendar_day`
        returned 400 ("dimension filter 'calendar_day' must be a scalar or a list of
        scalars, got date in it") for every daily dataset. The `calendar_year` cases above
        all bind to `int`, so nothing here exercised a dimension whose declared dtype makes
        FastAPI hand `resolve_analysis` a real `datetime.date`.
        """
        response = client.get(
            f"/v1/visualizations/map.json?{SALINITY}"
            "&analysis=diff&dimension=calendar_day&order=asc"
            "&calendar_day=2030-01-01&calendar_day=2030-01-02"
            "&model_group_id=500&scenario_id=7&aggregate_type=mean"
        )
        assert response.status_code == 200
        tile_url = response.json()["sources"]["data"]["tiles"][0]
        assert "/v1/data/{z}/{x}/{y}.pbf" in tile_url
        assert "analysis=diff" in tile_url
        assert "dimension=calendar_day" in tile_url
        assert "calendar_day=2030-01-01" in tile_url
        assert "calendar_day=2030-01-02" in tile_url

    def test_vector_map_without_an_analysis_says_no_analysis(self, client, vector_data):
        response = client.get(f"/v1/visualizations/map.json?{VECTOR}&calendar_year=2030")
        assert response.status_code == 200
        tile_url = response.json()["sources"]["data"]["tiles"][0]
        assert "/v1/data/{z}/{x}/{y}.pbf" in tile_url
        assert "analysis=" not in tile_url

    def test_time_series_line_data_csv_url_also_forwards_the_analysis_parameters(self, client, vector_data):
        """`get_data_uri` (base.py) has the exact same forwarding requirement as the tile
        URL template above -- covered separately here since it's a different call site
        (the chart's own `data.csv` source, not a tile), reached through a visualization
        that actually has one (`Map`'s vector branch only builds a `data.csv` URL as a
        PMTiles-mode fallback with no `request`, so `time-series-line` is used here
        instead).

        Built from the chart object rather than fetched from the spec route because the only
        dimension this fixture has two values of is `calendar_year`, and a chart differencing
        across time is what `validate_time_axis` now rejects. Forwarding is `get_data_uri`'s
        rule either way -- the map reaches it with the same analysis."""
        data_url = TimeSeriesLine(
            **dict(parse_qsl(VECTOR)),
            analysis="diff",
            dimension="calendar_year",
            order="asc",
            calendar_year=[2030, 2040],
            grid_cell="1",
        ).data_source.to_dict()["url"]
        assert "/v1/data.csv" in data_url
        assert "analysis=diff" in data_url
        assert "dimension=calendar_year" in data_url
        assert "order=asc" in data_url


class TestProjectOverlay:
    """The project overlay draws every element by its geometry, whatever its project type
    and however its model group's loader cased `gis_type` -- groups 701/1000/1001 say
    "polygon"/"line", 800 says "Polygon"/"Line", and a filter on one spelling left the
    others with nothing on the map but their labels.
    """

    QUERY = f"/v1/visualizations/map.json?{VECTOR}&calendar_year=2030&projects_model_group_id=1000"

    @staticmethod
    def evaluate(expression, properties):
        """The few MapLibre expressions the project filters use, evaluated as MapLibre would."""
        if not isinstance(expression, list):
            return expression
        op, *args = expression
        evaluate = TestProjectOverlay.evaluate
        if op == "literal":
            return args[0]
        if op == "get":
            return properties.get(args[0])
        if op == "coalesce":
            return next((value for arg in args if (value := evaluate(arg, properties)) is not None), None)
        if op == "downcase":
            return evaluate(args[0], properties).lower()
        if op == "all":
            return all(evaluate(arg, properties) for arg in args)
        if op == "!":
            return not evaluate(args[0], properties)
        if op == "in":
            return evaluate(args[0], properties) in evaluate(args[1], properties)
        left, right = (evaluate(arg, properties) for arg in args)
        if None in (left, right):
            return False  # MapLibre's comparisons error on null, and a filter that errors hides the feature
        return {"==": left == right, "<=": left <= right}[op]

    def element_layers(self, client):
        response = client.get(self.QUERY)
        assert response.status_code == 200
        return [layer for layer in response.json()["layers"] if layer.get("source-layer") == "project_element"]

    @pytest.mark.parametrize("gis_type", ["polygon", "Polygon", "line", "Line", "point", "Point"])
    @pytest.mark.parametrize("project_type_code", ["BH", "DI", "HR", "MC", "SR", "XX"])
    def test_every_element_is_drawn(self, client, vector_data, gis_type, project_type_code):
        feature = {"gis_type": gis_type, "project_type_code": project_type_code, "start_year": 2020}
        drawn_by = [layer["type"] for layer in self.element_layers(client) if self.evaluate(layer["filter"], feature)]
        expected = {
            "polygon": ["fill", "line"],
            "line": ["line"],
            "point": ["symbol" if project_type_code == "SR" else "circle"],
        }
        assert drawn_by == expected[gis_type.lower()]

    def test_elements_after_the_map_year_are_not_drawn(self, client, vector_data):
        feature = {"gis_type": "polygon", "project_type_code": "MC", "start_year": 2031}
        assert not any(self.evaluate(layer["filter"], feature) for layer in self.element_layers(client))

    def test_elements_without_a_start_year_are_drawn_in_every_year(self, client, vector_data):
        feature = {"gis_type": "polygon", "project_type_code": "MC", "start_year": None}
        drawn_by = [layer["type"] for layer in self.element_layers(client) if self.evaluate(layer["filter"], feature)]
        assert drawn_by == ["fill", "line"]

    def test_every_selected_model_group_reaches_the_tile_function(self, client, vector_data):
        """Martin reads a repeated query parameter as its last value, so the groups must
        arrive as one JSON array or all but the last group's projects disappear."""
        response = client.get(f"{self.QUERY}&projects_model_group_id=800")
        source_url = response.json()["sources"]["projects"]["url"]
        query = parse_qs(urlparse(source_url).query)
        assert [json.loads(value) for value in query["model_group_id"]] == [[1000, 800]]

    def test_the_retired_is_overlay_parameter_is_rejected_by_name(self, client, vector_data):
        response = client.get(f"{self.QUERY}&is_overlay=false")
        assert response.status_code == 400
        assert "'is_overlay' has been retired" in response.text


class TestChartDataUrlIsFetchable:
    """A chart's emitted `data.url` must not just LOOK right -- it must come back 200.

    `TestMapAnalysisTileRouting` above asserts on the shape of the emitted URL (which
    parameters it forwards); these follow the URL through and actually fetch it. That
    distinction is the whole point: the difference time-series chart emitted a URL that
    passed every shape assertion and still 400'd, because `get_data_uri` added the
    analysis's own collapsed dimension to `select` -- a column the analysis's output frame
    no longer has ("unable to find column \\"model_group_id\\"").
    """

    def _data_url(self, client, query):
        response = client.get(f"/v1/visualizations/time-series-line.json?{SALINITY}&{query}")
        assert response.status_code == 200
        return response.json()["data"]["url"]

    def _chart_data_url(self, **kwargs):
        """The same URL, built from the chart object rather than fetched from the route.

        Used for the cases where the analysis collapses the TIME column: the route rejects
        those now (`DatasetVisualization.validate_time_axis` -- there is no time axis left to
        plot), but `get_data_uri`'s `select` filtering is a separate rule that still has to
        hold for them, since the map reaches it with exactly the same collapse. Without a
        `request` the emitted base is the production host, so callers fetch the query back
        through `client` against the local path.
        """
        return TimeSeriesLine(**SALINITY_PARAMS, **kwargs).data_source.to_dict()["url"]

    def test_difference_over_model_group_id_is_fetchable(self, client, two_model_group_salinity_data):
        data_url = self._data_url(
            client,
            "analysis=diff&dimension=model_group_id&order=asc"
            "&model_group_id=500&model_group_id=521"
            "&scenario_id=7&aggregate_type=mean&grid_cell=1",
        )
        assert "/v1/data.csv" in data_url
        assert "analysis=diff" in data_url
        assert client.get(data_url).status_code == 200

    def test_the_collapsed_dimension_is_not_selected_back(self, client, two_model_group_salinity_data):
        """It still has to be SENT -- the two values are what the difference is taken
        between -- so this pins the asymmetry, not just the absence."""
        data_url = self._data_url(
            client,
            "analysis=diff&dimension=model_group_id&order=asc"
            "&model_group_id=500&model_group_id=521"
            "&scenario_id=7&aggregate_type=mean&grid_cell=1",
        )
        query = parse_qs(urlparse(data_url).query)
        assert query["model_group_id"] == ["500", "521"]
        assert "model_group_id" not in query["select"][0].split(",")

    def test_a_collapsed_time_column_is_also_dropped(self, client, two_model_group_salinity_data):
        """The time column reaches `select` by a DIFFERENT path than the multi-value
        dimensions -- it goes in unconditionally -- so a `diff` over `calendar_day`
        hit the identical "unable to find column" failure even once the multi-value path was
        guarded. Guarding the finished list instead of each append is what covers both.

        (A time-series chart differencing across time has no time axis left to plot, and the
        SPEC route rejects that outright now -- see `validate_time_axis`. The URL is built
        from the chart object here for that reason: this is about the request being
        well-formed, which is the map's case too.)
        """
        data_url = self._chart_data_url(
            analysis="diff",
            dimension="calendar_day",
            order="asc",
            calendar_day=["2030-01-01", "2030-01-02"],
            model_group_id=[500, 521],
            scenario_id=7,
            aggregate_type="mean",
            grid_cell="1",
        )
        query = parse_qs(urlparse(data_url).query)
        assert "calendar_day" not in query["select"][0].split(",")
        assert query["calendar_day"] == ["2030-01-01", "2030-01-02"]
        assert client.get(f"/v1/data.csv?{urlparse(data_url).query}").status_code == 200

    def test_a_multi_valued_dimension_the_analysis_keeps_is_still_selected_back(
        self, client, two_model_group_salinity_data
    ):
        """The guard must be narrow: an uncollapsed dimension given two values is a real
        compare channel and still belongs in `select`. Here the difference is taken over
        `calendar_day`, so `model_group_id` survives the analysis and must come back."""
        data_url = self._chart_data_url(
            analysis="diff",
            dimension="calendar_day",
            order="asc",
            calendar_day=["2030-01-01", "2030-01-02"],
            model_group_id=[500, 521],
            scenario_id=7,
            aggregate_type="mean",
            grid_cell="1",
        )
        query = parse_qs(urlparse(data_url).query)
        assert "model_group_id" in query["select"][0].split(",")
        assert client.get(f"/v1/data.csv?{urlparse(data_url).query}").status_code == 200

    def test_without_an_analysis_a_multi_valued_dimension_is_still_selected_back(
        self, client, two_model_group_salinity_data
    ):
        data_url = self._data_url(
            client,
            "model_group_id=500&model_group_id=521&scenario_id=7&aggregate_type=mean&grid_cell=1",
        )
        query = parse_qs(urlparse(data_url).query)
        assert "model_group_id" in query["select"][0].split(",")
        assert client.get(data_url).status_code == 200


class TestCors:
    """The portal is served from a different origin than the API, so CORS must permit it.

    Whether the allow-origin header comes back as `*` or as the echoed origin is a
    Starlette implementation detail that has changed across releases (the condition moved
    from `allow_all_origins and has_cookie` to `allow_all_origins and allow_credentials`),
    so these assert only that the requesting origin is permitted.
    """

    ORIGIN = "https://example.com"

    def test_request_origin_is_permitted(self, client, vector_data):
        response = client.get("/v1/variables.json", headers={"Origin": self.ORIGIN})
        assert response.headers["access-control-allow-origin"] in ("*", self.ORIGIN)

    def test_credentials_are_allowed(self, client, vector_data):
        response = client.get("/v1/variables.json", headers={"Origin": self.ORIGIN})
        assert response.headers["access-control-allow-credentials"] == "true"

    def test_preflight_advertises_methods_and_headers(self, client, vector_data):
        response = client.options(
            f"/v1/data.csv?{VECTOR}",
            headers={
                "Origin": self.ORIGIN,
                "Access-Control-Request-Method": "GET",
                "Access-Control-Request-Headers": "X-Custom",
            },
        )
        assert response.status_code == 200
        assert "GET" in response.headers["access-control-allow-methods"]
        assert "X-Custom" in response.headers["access-control-allow-headers"]


class TestClientJoinedMap:
    """`vector_join=client`: the map style points at the bare grid tiles and names the
    values for the client to load into feature state."""

    QUERY = f"{VECTOR}&calendar_year=2030&vector_join=client"

    def _style(self, client, query=QUERY):
        response = client.get(f"/v1/visualizations/map.json?{query}")
        assert response.status_code == 200
        return response.json()

    def test_the_source_is_the_bare_grid_tiles_from_martin(self, client, vector_data):
        source = self._style(client)["sources"]["data"]
        assert source == {"type": "vector", "url": f"{config.STATIC_TILES_BASE_URL}/ecoregion_v001"}

    def test_the_source_is_the_same_for_every_selection_on_the_grid(self, client, vector_data):
        """What lets a client keep the loaded tiles across a variable/year switch."""
        a = self._style(client)["sources"]["data"]
        b = self._style(client, f"{VECTOR}&calendar_year=2040&vector_join=client")["sources"]["data"]
        assert a == b

    def test_the_fill_reads_feature_state(self, client, vector_data):
        (fill,) = [layer for layer in self._style(client)["layers"] if layer["id"] == "data-layer-fill"]
        expr = json.dumps(fill["paint"]["fill-color"])
        assert '["feature-state", "value"]' in expr
        assert '["get", "value"]' not in expr

    def test_the_values_url_is_the_same_request_as_grid_cell_value_rows(self, client, vector_data):
        feature_values = self._style(client)["metadata"]["cpra:feature_values"]
        assert (feature_values["source"], feature_values["source_layer"]) == ("data", "boundary")

        url = urlparse(feature_values["url"])
        assert url.path == "/v1/data.csv"
        query = parse_qs(url.query)
        assert query["calendar_year"] == ["2030"]
        assert query["select"] == ["grid_cell,value"]
        assert "vector_join" not in query

        response = client.get(f"{url.path}?{url.query}")
        assert response.status_code == 200
        df = pl.read_csv(io.BytesIO(response.content))
        assert df.columns == ["grid_cell", "value"]
        assert df.height > 0

    def test_the_values_url_carries_the_analysis(self, client, vector_data):
        style = self._style(
            client,
            f"{VECTOR}&analysis=diff&dimension=calendar_year&order=asc"
            "&calendar_year=2030&calendar_year=2040&vector_join=client",
        )
        url = urlparse(style["metadata"]["cpra:feature_values"]["url"])
        query = parse_qs(url.query)
        assert query["analysis"] == ["diff"]
        assert query["dimension"] == ["calendar_year"]
        response = client.get(f"{url.path}?{url.query}")
        assert response.status_code == 200
        assert pl.read_csv(io.BytesIO(response.content)).columns == ["grid_cell", "value"]

    def test_the_server_join_is_still_the_default(self, client, vector_data):
        style = self._style(client, f"{VECTOR}&calendar_year=2030")
        assert "/v1/data/{z}/{x}/{y}.pbf" in style["sources"]["data"]["tiles"][0]
        assert "metadata" not in style
