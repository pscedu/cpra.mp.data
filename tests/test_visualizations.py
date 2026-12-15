"""Tests for how visualizations label and parse the grid cell they were asked for.

A visualization never reads data itself — it emits a spec pointing at a `data.csv` URL and
has to describe that response correctly in advance: which `grid_cell` values to expect, and
whether they arrive as numbers or strings. Both answers change when a vector grid is
queried by coordinate rather than by grid cell ID, so they are pinned here. What the reader
is *shown* is a third answer, since a coordinate names a point but the data describes the
cell that contains it — including which color shows it, which has to be the one the map
drew the same grid cell with.

The stacked bars have their own file, `test_stacked_bar.py`.
"""

import math
from typing import ClassVar

import pytest
from rasterio.crs import CRS
from rasterio.warp import transform
from shapely.geometry import box

from cpra.mp.data.analysis.request.errors import RequestError
from cpra.mp.data.grids import GRIDS
from cpra.mp.data.visualizations.base import (
    DatasetVisualization,
    analysis_chain,
    grid_cell_tokens,
    is_grid_cell_ids,
)
from cpra.mp.data.visualizations.colors import MAP_SELECTION, MAP_SELECTION_OVERFLOW
from cpra.mp.data.visualizations.dimension_line import DimensionLine, chartable_dimensions
from cpra.mp.data.visualizations.map import (
    GRID_DOMAIN_AREA,
    GRID_LABEL_CELL_PX,
    GRID_LABEL_DEFAULT_ZOOM,
    GRID_LINE_CELL_PX,
    GRID_LINE_FADE_ZOOMS,
    METERS_PER_PIXEL_Z0,
    Map,
)
from cpra.mp.data.visualizations.sediment_dynamics import SedimentDynamics
from cpra.mp.data.visualizations.species_stacked_bar import SpeciesStackedBar
from cpra.mp.data.visualizations.stacked_bar import StackedBar
from cpra.mp.data.visualizations.time_series_line import TimeSeriesLine
from tests.factories import write_grid_geometry

ANNUAL_VECTOR = {"variable": "ssf", "grid": "ecoregion_v001", "time_unit": "annual"}
ANNUAL_RASTER = {"variable": "vct", "grid": "veg_grid_cell_v001", "time_unit": "annual"}

# Two coordinates inside cell 7, one inside cell 8, and one in neither.
INSIDE = (-91.5, 29.5)
ALSO_INSIDE = (-91.49, 29.49)
IN_CELL_8 = (-91.3, 29.5)
OUTSIDE = (-92.5, 30.5)


@pytest.fixture
def ecoregion_geometry(geometry_path):
    """10km squares around `INSIDE` and `IN_CELL_8`, as ecoregion_v001 cells 7 and 8.

    Each is big enough to hold its own coordinates — `ALSO_INSIDE` lands in cell 7 too, so
    the shared-cell case is reachable — and far enough from `OUTSIDE` that it isn't.
    """

    def square(lng, lat):
        x, y = [c[0] for c in transform(CRS.from_epsg(4326), CRS.from_epsg(26915), [lng], [lat])]
        return box(x - 5000, y - 5000, x + 5000, y + 5000)

    return write_grid_geometry(
        geometry_path,
        "ecoregion_v001",
        [(7, square(*INSIDE)), (8, square(*IN_CELL_8))],
    )


def _grid_cell(*coords):
    """Flatten coordinate pairs into a `grid_cell` query value."""
    return ",".join([str(c) for pair in coords for c in pair])


class TestGridCellTokens:
    def test_splits_a_comma_separated_string(self):
        assert grid_cell_tokens("1,2,3") == ["1", "2", "3"]

    def test_strips_surrounding_whitespace(self):
        """unpack_values strips too, so the API's own ID/coordinate check sees the same
        tokens this one does."""
        assert grid_cell_tokens(" 1 , 2 ") == ["1", "2"]

    def test_accepts_a_sequence(self):
        """Notebook callers pass a list rather than a query-string fragment."""
        assert grid_cell_tokens([1, 2]) == ["1", "2"]


class TestIsGridCellIds:
    def test_digit_tokens_are_ids(self):
        assert is_grid_cell_ids("1,2") is True

    def test_a_decimal_point_makes_it_coordinates(self):
        assert is_grid_cell_ids("29.5,91.0") is False

    def test_a_sign_makes_it_coordinates(self):
        """A negative longitude has no decimal point but is still not an ID."""
        assert is_grid_cell_ids("-91,29") is False

    def test_an_absent_grid_cell_is_ids(self):
        """No filter means the whole grid, which is keyed by ID."""
        assert is_grid_cell_ids(None) is True


class TestGridCells:
    """`grid_cells` has to equal what the API puts in its own `grid_cell` column, since
    scale domains and lookup keys are matched against it."""

    def test_vector_ids_stay_integers(self):
        viz = DatasetVisualization(**ANNUAL_VECTOR, grid_cell="1,2")
        assert viz.grid_cells == [1, 2]

    def test_vector_coordinates_resolve_to_cell_ids(self, ecoregion_geometry):
        """The data endpoint reports a vector grid cell by ID however it was selected, so a
        coordinate has to be resolved here to know what to match against."""
        viz = DatasetVisualization(**ANNUAL_VECTOR, grid_cell=_grid_cell(INSIDE, IN_CELL_8))
        assert viz.grid_cells == [7, 8]

    def test_coordinates_outside_the_grid_are_dropped(self, ecoregion_geometry):
        """The API omits them from the data, so keeping them here would leave a legend entry
        and a tooltip slot with nothing behind them."""
        viz = DatasetVisualization(**ANNUAL_VECTOR, grid_cell=_grid_cell(INSIDE, OUTSIDE))
        assert viz.grid_cells == [7]

    def test_coordinates_in_one_cell_collapse(self, ecoregion_geometry):
        """The response carries one series for the cell, so a second entry would be a key
        the data never matches."""
        viz = DatasetVisualization(**ANNUAL_VECTOR, grid_cell=_grid_cell(INSIDE, ALSO_INSIDE))
        assert viz.grid_cells == [7]

    def test_raster_coordinates_become_pair_labels(self):
        """A raster grid has no IDs, so its grid cell stays the coordinate it was given."""
        viz = DatasetVisualization(**ANNUAL_RASTER, grid_cell="-91.5,29.5")
        assert viz.grid_cells == ["-91.5,29.5"]

    def test_raster_coordinates_are_normalized_through_float(self):
        """The API labels with str(float(token)), so `91` comes back as `91.0`."""
        viz = DatasetVisualization(**ANNUAL_RASTER, grid_cell="91,29")
        assert viz.grid_cells == ["91.0,29.0"]


class TestGridCellLabels:
    """What the reader sees where there's room for it — the legend. A coordinate identifies
    the point asked about, but the values belong to the whole grid cell containing it, so
    both are shown."""

    def test_vector_ids_are_shown_bare(self):
        viz = DatasetVisualization(**ANNUAL_VECTOR, grid_cell="1,2")
        assert viz.grid_cell_labels == ["1", "2"]

    def test_vector_coordinates_are_shown_with_the_resolved_cell(self, ecoregion_geometry):
        viz = DatasetVisualization(**ANNUAL_VECTOR, grid_cell=_grid_cell(INSIDE))
        assert viz.grid_cell_labels == ["7 (-91.5, 29.5)"]

    def test_a_shared_cell_is_labeled_with_the_first_coordinate(self, ecoregion_geometry):
        """The two coordinates are one series in the data, so they're one legend entry, and
        the first of them is what names it."""
        viz = DatasetVisualization(**ANNUAL_VECTOR, grid_cell=_grid_cell(INSIDE, ALSO_INSIDE))
        assert viz.grid_cell_labels == ["7 (-91.5, 29.5)"]

    def test_raster_coordinates_are_shown_parenthesized(self):
        """A raster pixel has no ID to report, so the coordinate stands alone."""
        viz = DatasetVisualization(**ANNUAL_RASTER, grid_cell="-91.5,29.5")
        assert viz.grid_cell_labels == ["(-91.5, 29.5)"]

    def test_labels_stay_aligned_with_grid_cells(self, ecoregion_geometry):
        """The chart zips them together by position, so dropping and collapsing have to
        happen to all three lists at once."""
        viz = DatasetVisualization(**ANNUAL_VECTOR, grid_cell=_grid_cell(INSIDE, OUTSIDE, ALSO_INSIDE, IN_CELL_8))
        assert len(viz.grid_cell_labels) == len(viz.grid_cell_short_labels) == len(viz.grid_cells) == 2


class TestGridCellUserLabels:
    """The short labels a reader gives the map's pins (`grid_cell_label`), one per selected
    geography in selection order. They name a series wherever its grid cell is named, so a
    line can be matched to its pin by more than its color."""

    def test_a_label_leads_the_legend_and_tooltip_labels(self, ecoregion_geometry):
        viz = DatasetVisualization(**ANNUAL_VECTOR, grid_cell=_grid_cell(INSIDE, IN_CELL_8), grid_cell_label="A,")
        assert viz.grid_cell_labels == ["A · 7 (-91.5, 29.5)", "8 (-91.3, 29.5)"]
        assert viz.grid_cell_short_labels == ["A · 7", "8"]

    def test_raster_coordinates_and_ids_take_labels_too(self):
        raster = DatasetVisualization(**ANNUAL_RASTER, grid_cell="-91.5,29.5", grid_cell_label="12")
        assert raster.grid_cell_labels == ["12 · (-91.5, 29.5)"]
        ids = DatasetVisualization(**ANNUAL_VECTOR, grid_cell="1,2", grid_cell_label=",B")
        assert ids.grid_cell_labels == ["1", "B · 2"]

    def test_labels_follow_the_selection_past_a_dropped_coordinate(self, ecoregion_geometry):
        """A label is its pin's, as a color is: a coordinate outside the grid takes its label
        with it rather than handing it to the next series."""
        viz = DatasetVisualization(**ANNUAL_VECTOR, grid_cell=_grid_cell(OUTSIDE, IN_CELL_8), grid_cell_label="A,B")
        assert viz.grid_cell_labels == ["B · 8 (-91.3, 29.5)"]

    def test_a_shared_cell_takes_the_first_pins_label(self, ecoregion_geometry):
        viz = DatasetVisualization(**ANNUAL_VECTOR, grid_cell=_grid_cell(INSIDE, ALSO_INSIDE), grid_cell_label="A,B")
        assert viz.grid_cell_short_labels == ["A · 7"]

    def test_labels_are_left_off_the_data_url(self):
        viz = TimeSeriesLine(**ANNUAL_VECTOR, grid_cell="1,2", grid_cell_label="A,B")
        assert "grid_cell_label" not in viz.chart().to_dict()["data"]["url"]


class TestGridCellShortLabels:
    """What goes where a full label would crowd out the numbers — a tooltip row."""

    def test_vector_ids_are_unchanged(self):
        viz = DatasetVisualization(**ANNUAL_VECTOR, grid_cell="1,2")
        assert viz.grid_cell_short_labels == ["1", "2"]

    def test_a_resolved_cell_drops_the_coordinate(self, ecoregion_geometry):
        """The ID is what the values describe; the legend still carries the coordinate that
        selected it."""
        viz = DatasetVisualization(**ANNUAL_VECTOR, grid_cell=_grid_cell(INSIDE))
        assert viz.grid_cell_short_labels == ["7"]

    def test_a_shared_cell_appears_once(self, ecoregion_geometry):
        """One series in the data, so one tooltip row."""
        viz = DatasetVisualization(**ANNUAL_VECTOR, grid_cell=_grid_cell(INSIDE, ALSO_INSIDE))
        assert viz.grid_cell_short_labels == ["7"]

    def test_raster_coordinates_are_kept(self):
        """There's no ID to fall back on, so dropping the coordinate would leave nothing."""
        viz = DatasetVisualization(**ANNUAL_RASTER, grid_cell="-91.5,29.5")
        assert viz.grid_cell_short_labels == ["(-91.5, 29.5)"]


class TestGridCellColors:
    """The chart is read beside the map, so a grid cell has to be the same color in both.

    The map colors a pin by its place in the selection and gives a cell the color of the
    first pin inside it, while these lists hold only the grid cells the data carries — so
    a color has to follow the selection, not the list it ends up in.
    """

    def test_ids_take_the_palette_in_order(self):
        viz = DatasetVisualization(**ANNUAL_VECTOR, grid_cell="1,2")
        assert viz.grid_cell_colors == MAP_SELECTION[:2]

    def test_raster_coordinates_take_the_palette_in_order(self):
        viz = DatasetVisualization(**ANNUAL_RASTER, grid_cell=_grid_cell(INSIDE, IN_CELL_8))
        assert viz.grid_cell_colors == MAP_SELECTION[:2]

    def test_a_shared_cell_keeps_the_first_coordinates_color(self, ecoregion_geometry):
        """Both pins are drawn, but the cell's outline — and its one series — is the first
        pin's color."""
        viz = DatasetVisualization(**ANNUAL_VECTOR, grid_cell=_grid_cell(INSIDE, ALSO_INSIDE))
        assert viz.grid_cell_colors == [MAP_SELECTION[0]]

    def test_a_pin_sharing_a_cell_does_not_shift_the_next_cell(self, ecoregion_geometry):
        """The bug this guards: cell 8 is the third pin, so it's the third color, even though
        it's the second series. Pairing the palette with the series would make it cyan."""
        viz = DatasetVisualization(**ANNUAL_VECTOR, grid_cell=_grid_cell(INSIDE, ALSO_INSIDE, IN_CELL_8))
        assert viz.grid_cells == [7, 8]
        assert viz.grid_cell_colors == [MAP_SELECTION[0], MAP_SELECTION[2]]

    def test_a_coordinate_outside_the_grid_does_not_shift_the_next_cell(self, ecoregion_geometry):
        """It has no series and no cell outline, but it did take a pin color with it."""
        viz = DatasetVisualization(**ANNUAL_VECTOR, grid_cell=_grid_cell(OUTSIDE, IN_CELL_8))
        assert viz.grid_cells == [8]
        assert viz.grid_cell_colors == [MAP_SELECTION[1]]

    def test_colors_stay_aligned_with_grid_cells(self, ecoregion_geometry):
        viz = DatasetVisualization(**ANNUAL_VECTOR, grid_cell=_grid_cell(INSIDE, OUTSIDE, ALSO_INSIDE, IN_CELL_8))
        assert len(viz.grid_cell_colors) == len(viz.grid_cells) == 2

    def test_a_selection_past_the_palette_is_drawn_black(self):
        """As the UI draws it: the palette holds as many colors as a visualization allows
        grid cells, so past its end there is nothing left to tell them apart with."""
        viz = DatasetVisualization(**ANNUAL_VECTOR, grid_cell=",".join(str(i) for i in range(12)))
        assert viz.grid_cell_colors[10:] == [MAP_SELECTION_OVERFLOW] * 2


class TestTimeSeriesLineColorScale:
    """The color scale pairs `domain` with `range` positionally, so the spec is where the
    two lists being the same length stops being an implementation detail."""

    def _color_scale(self, **kwargs):
        spec = TimeSeriesLine(**ANNUAL_VECTOR, **kwargs).chart().to_dict()
        return spec["layer"][0]["encoding"]["color"]["scale"]

    def test_the_range_is_the_selections_colors(self, ecoregion_geometry):
        scale = self._color_scale(grid_cell=_grid_cell(INSIDE, ALSO_INSIDE, IN_CELL_8))
        assert scale["domain"] == ["7 (-91.5, 29.5)", "8 (-91.3, 29.5)"]
        assert scale["range"] == [MAP_SELECTION[0], MAP_SELECTION[2]]

    def test_the_whole_palette_is_not_handed_over(self):
        """A range longer than the domain leaves Vega assigning colors to nothing, and hides
        whether the two ever lined up."""
        scale = self._color_scale(grid_cell="1,2")
        assert len(scale["range"]) == len(scale["domain"]) == 2


class TestDifferenceSubtitle:
    """A difference chart names the two values it subtracts under its title, truncated at
    the plot width -- value labels are long enough to overrun a small container."""

    DIFF: ClassVar[dict] = {
        "analysis": "diff",
        "dimension": "model_group_id",
        "order": "desc",
        "model_group_id": [705, 706],
    }

    def _title(self, cls, **kwargs):
        spec = cls(**ANNUAL_VECTOR, grid_cell="1,2", **kwargs).chart().to_dict()
        # A difference chart leads with its zero rule, which has no title of its own.
        return next(layer["title"] for layer in spec["layer"] if "title" in layer)

    @pytest.mark.parametrize("cls", [TimeSeriesLine, StackedBar])
    def test_a_difference_is_subtitled_with_its_operands(self, cls):
        title = self._title(cls, **self.DIFF)
        assert title["text"].endswith(" Difference")
        assert title["subtitle"] == ["Plan Implementation Scenario: 706 − 705"]
        assert "containerSize()" in title["limit"]["expr"]

    def test_no_analysis_keeps_a_plain_title(self):
        assert isinstance(self._title(TimeSeriesLine), str)


class TestDataSourceParse:
    """Vega-Lite needs the CSV field types up front; a raster grid's coordinate label is not
    a number, but a vector grid's cell ID always is."""

    @pytest.fixture
    def viz(self):
        return DatasetVisualization(**ANNUAL_VECTOR)

    def _parse(self, viz, **kwargs):
        source = viz.get_data_source(**ANNUAL_VECTOR, **kwargs)
        return source.to_dict()["format"]["parse"]

    def test_vector_ids_are_parsed_as_numbers(self, viz):
        assert self._parse(viz, grid_cell="1,2")["grid_cell"] == "number"

    def test_vector_coordinates_are_parsed_as_numbers_too(self, viz):
        """They come back as the cell IDs they resolved to."""
        assert self._parse(viz, grid_cell="-91.5,29.5")["grid_cell"] == "number"

    def test_an_unfiltered_vector_grid_is_parsed_as_numbers(self, viz):
        assert self._parse(viz)["grid_cell"] == "number"

    def test_raster_grid_cell_is_left_as_strings(self):
        viz = DatasetVisualization(**ANNUAL_RASTER)
        source = viz.get_data_source(**ANNUAL_RASTER, grid_cell="-91.5,29.5")
        assert "grid_cell" not in source.to_dict()["format"]["parse"]


class TestAnalysisChain:
    """`analysis_chain(implied, chain)` — how a chart's own analysis composes with the
    caller's.

    The implied one always leads: it is what produces the shape every layer of the chart
    reads, and an analysis appended before it would be operating on a frame the chart's
    source does not have yet.
    """

    def test_no_caller_chain_is_just_the_implied_one(self):
        assert analysis_chain("sediment_dynamics", None) == "sediment_dynamics"

    def test_an_empty_caller_chain_is_too(self):
        """`""` is what an `analysis=` the caller sent with no value arrives as, and an
        empty name in a chain is a 400 two layers down."""
        assert analysis_chain("sediment_dynamics", "") == "sediment_dynamics"

    def test_a_callers_chain_is_kept_after_it(self):
        assert analysis_chain("sediment_dynamics", "diff") == "sediment_dynamics,diff"

    def test_the_implied_one_is_not_repeated(self):
        """A caller who names it explicitly -- an old permalink, a notebook copying a URL
        out of a spec -- gets one of it, not two. Chaining an analysis onto itself is a
        different request, and not the one they asked for."""
        assert analysis_chain("sediment_dynamics", "sediment_dynamics,diff") == ("sediment_dynamics,diff")


class TestRequestItems:
    """`DatasetVisualization.request_items(items)` — the same rule applied to the raw query
    pairs, which is what the spec route decodes.

    Stated as a classmethod because the route decodes BEFORE it constructs: there is no
    instance to ask yet when the analysis has to be known.
    """

    def test_a_chart_with_no_implied_analysis_passes_its_items_through(self):
        items = [("variable", "ssf"), ("analysis", "diff")]
        assert DatasetVisualization.request_items(items) == items

    def test_the_implied_analysis_is_added(self):
        assert SedimentDynamics.request_items([("variable", "elev")]) == [
            ("variable", "elev"),
            ("analysis", "sediment_dynamics"),
        ]

    def test_a_callers_analysis_is_chained_onto_it(self):
        assert SedimentDynamics.request_items([("analysis", "diff")]) == [("analysis", "sediment_dynamics,diff")]

    def test_repeated_analysis_parameters_are_one_chain(self):
        """`analysis=a&analysis=b` and `analysis=a,b` are the same request -- the decoder
        joins repeats the same way (`request.unified.partition_query`), and this runs before
        it."""
        assert SedimentDynamics.request_items([("analysis", "diff"), ("analysis", "lnd_chng")]) == [
            ("analysis", "sediment_dynamics,diff,lnd_chng")
        ]


class TestTimeAxisGate:
    """`DatasetVisualization.validate_time_axis` — a chart that plots time against an
    analysis whose output has no time column left.

    `diff` over `calendar_year` is the shipped case, and the rule is keyed on the RESOLVED
    analysis rather than on a name because that is the only way to see it: the same `diff`
    over `model_group_id` keeps its years, so the collapse is chosen per request. Nothing
    failed before this check. `get_data_uri` already drops a collapsed dimension from
    `select`, so the request succeeded and the chart came back 200 with a time transform
    reading a field the response did not carry.
    """

    COLLAPSES_TIME: ClassVar[dict] = {
        "analysis": "diff",
        "dimension": "calendar_year",
        "order": "asc",
        "calendar_year": [2050, 2060],
    }
    KEEPS_TIME: ClassVar[dict] = {
        "analysis": "diff",
        "dimension": "model_group_id",
        "order": "asc",
        "model_group_id": [705, 706],
    }

    def test_a_time_series_line_rejects_a_collapsed_time_column(self):
        viz = TimeSeriesLine(**ANNUAL_VECTOR, **self.COLLAPSES_TIME)
        with pytest.raises(RequestError, match="collapses calendar_year"):
            viz.validate_time_axis()

    def test_a_stacked_bar_rejects_it_too(self):
        """Every chart plots time, so the rejection is not `TimeSeriesLine`'s alone."""
        viz = StackedBar(**ANNUAL_VECTOR, **self.COLLAPSES_TIME)
        with pytest.raises(RequestError, match="collapses calendar_year"):
            viz.validate_time_axis()

    def test_the_map_accepts_it(self):
        """`Meta.time_axis = False`: a map draws one instant, so a result with no time column
        is exactly what it wants. This is the visualization the error text sends readers to,
        which makes it the one that has to work."""
        Map(**ANNUAL_VECTOR, **self.COLLAPSES_TIME).validate_time_axis()

    def test_an_analysis_that_keeps_the_time_column_is_fine(self):
        """The gate is about the time column specifically -- a `diff` over `model_group_id`
        collapses a dimension too, and still has a year per row to plot against."""
        TimeSeriesLine(**ANNUAL_VECTOR, **self.KEEPS_TIME).validate_time_axis()

    def test_no_analysis_is_fine(self):
        TimeSeriesLine(**ANNUAL_VECTOR).validate_time_axis()

    def test_the_spec_is_what_applies_it(self):
        """Checked in `spec` rather than in each `chart()`, so a notebook caller reaches it
        the same way the route does."""
        with pytest.raises(RequestError, match="Use the map visualization"):
            _ = TimeSeriesLine(**ANNUAL_VECTOR, **self.COLLAPSES_TIME).spec

    def test_lnd_chng_keeps_its_time_column(self):
        """The reported case, and it is no longer a rejection.

        `lnd_chng` compares each selected year against a derived baseline year and returns
        one row per comparison year, so a chart over it has a series to draw. It used to
        fold `calendar_year` away and the gate had to catch it BEFORE the decode, because
        resolving raised for the comparison year the portal's chart URL never sent -- the
        caller was told to supply a year for a chart that could not have drawn the result
        with one. Both halves of that are gone: no year is every year, and every year is a
        row.
        """
        viz = TimeSeriesLine(**ANNUAL_VECTOR, analysis="lnd_chng", model_group_id=705)
        viz.validate_time_axis()
        assert viz.collapsed_time_column is None

    def test_a_collapse_of_another_dimension_is_not_it(self):
        """`lnd_conf` folds `scenario_id`, which is not the time column -- the gate has to
        stay specific to the axis the chart actually plots."""
        assert TimeSeriesLine(**ANNUAL_VECTOR, analysis="lnd_conf").collapsed_time_column is None


class TestNumberFormat:
    """`Visualization.number_format` -- the d3 format every chart's tooltips use. An
    analysis that declares `Meta.display_number_format` overrides its input variable's;
    `lnd_conf`'s weighted fraction was shown in `lnd_type`'s integer `d`, so every value
    read `0` or `1` and overlapping lines in a multi-point chart could not be told apart.
    """

    def test_a_plain_variable_uses_its_own(self):
        assert TimeSeriesLine(**ANNUAL_VECTOR).number_format == ".1f"

    def test_an_analysis_declaring_one_overrides_the_variable(self):
        assert TimeSeriesLine(**ANNUAL_VECTOR, analysis="lnd_conf").number_format == ".3f"

    def test_a_chain_takes_its_first_stage(self):
        viz = TimeSeriesLine(
            **ANNUAL_VECTOR,
            analysis="lnd_conf,diff",
            calendar_year=[2040, 2050],
            dimension="calendar_year",
            order="asc",
        )
        assert viz.number_format == ".3f"

    def test_an_analysis_declaring_none_keeps_the_variable(self):
        viz = TimeSeriesLine(**ANNUAL_VECTOR, analysis="lnd_chng", model_group_id=705)
        assert viz.number_format == ".1f"


class TestSpeciesStackedBarNeedsItsVariable:
    """`SpeciesStackedBar.validate` — the chart is a breakdown of one variable's species,
    and every property on it dereferenced the presentation variable without checking there
    was one. An analysis that fixes its own inputs has none (`lnd_type_plus` folds three
    variables into one categorical result), which made an ordinary bad request a 500.
    """

    def test_an_input_fixing_analysis_is_rejected(self):
        viz = SpeciesStackedBar(analysis="lnd_type_plus", grid_cell="-92.2,29.7")
        with pytest.raises(RequestError, match="no single variable"):
            viz.validate()

    def test_another_variable_is_rejected(self):
        """`veg_species_code` is not a column of an `ssf` result either -- that failed as an
        "unable to find column" on the chart's own data URL rather than as a 500, which is
        the same request being wrong in a less visible way."""
        viz = SpeciesStackedBar(**ANNUAL_VECTOR)
        with pytest.raises(RequestError, match="'ssf'"):
            viz.validate()

    def test_its_own_variable_is_accepted(self):
        SpeciesStackedBar(variable="veg_species", grid="veg_grid_cell_v001", time_unit="annual").validate()


class TestMapBaseStyle:
    """The style's font and sprite URLs, in the shape Martin serves them. MapLibre fills in
    `{fontstack}` and `{range}` (`0-255`) and appends `.json`/`.png` to the sprite itself,
    so neither URL carries an extension."""

    def test_glyphs_use_martins_font_route(self):
        style = Map(**ANNUAL_VECTOR).get_base_style()
        assert style["glyphs"] == "https://api.mpdp.coastal.la.gov/tiles/font/{fontstack}/{range}"

    def test_the_sprite_is_named(self):
        style = Map(**ANNUAL_VECTOR).get_base_style()
        assert style["sprite"] == "https://api.mpdp.coastal.la.gov/tiles/sprite/basemap_mp2023"


class TestGridLineZoom:
    """Grid lines fade in once a grid's cells are big enough on screen to hold them, at a
    zoom worked out from the grid's cell count rather than set per grid."""

    def _line_paint(self, viz):
        layers = viz.vector_layers("data-layer", "data", line_zoom=viz.grid_line_zoom)
        return next(layer for layer in layers if layer["id"] == "data-layer-line")["paint"]

    def test_lines_are_full_where_a_cell_reaches_the_pixel_threshold(self):
        zoom = Map(**ANNUAL_VECTOR).grid_line_zoom
        cell_size = math.sqrt(GRID_DOMAIN_AREA / GRIDS["ecoregion_v001"].id_count)
        assert cell_size * 2**zoom / METERS_PER_PIXEL_Z0 == pytest.approx(GRID_LINE_CELL_PX)

    def test_four_times_the_cells_is_one_zoom_later(self, monkeypatch):
        grid = GRIDS["ecoregion_v001"]
        coarse = Map(**ANNUAL_VECTOR).grid_line_zoom
        monkeypatch.setattr(grid, "id_count", grid.id_count * 4)
        assert Map(**ANNUAL_VECTOR).grid_line_zoom == pytest.approx(coarse + 1)

    def test_the_lines_fade_in_before_it_then_ramp_after(self):
        viz = Map(**ANNUAL_VECTOR)
        z = viz.grid_line_zoom
        paint = self._line_paint(viz)
        assert paint["line-opacity"][3:] == [z - GRID_LINE_FADE_ZOOMS, 0, z, 1]
        assert paint["line-width"][3:] == [z, 0.5, z + 6, 3]
        assert paint["line-color"][3:] == [z, "#DDDDDD", z + 6, "#666666"]

    def test_with_no_cell_count_the_lines_keep_the_fixed_ramp(self, monkeypatch):
        monkeypatch.setattr(GRIDS["ecoregion_v001"], "id_count", None)
        viz = Map(**ANNUAL_VECTOR)
        assert viz.grid_line_zoom is None
        paint = self._line_paint(viz)
        assert "line-opacity" not in paint
        assert paint["line-width"] == viz.linear_zoom(0.5, 3)

    def test_a_raster_grid_has_no_lines_to_place(self):
        assert Map(**ANNUAL_RASTER).grid_line_zoom is None


class TestGridLabelZoom:
    """Grid labels appear once a grid's cells are big enough on screen to hold one, at a
    zoom worked out from the grid's cell count the same way as the lines'."""

    def _label_layer(self, viz):
        layers = viz.vector_layers("data-layer", "data", label_zoom=viz.grid_label_zoom)
        return next(layer for layer in layers if layer["id"] == "data-layer-label")

    def test_labels_show_where_a_cell_reaches_the_pixel_threshold(self):
        viz = Map(**ANNUAL_VECTOR)
        assert viz.grid_label_zoom == pytest.approx(viz.grid_cell_zoom(GRID_LABEL_CELL_PX))
        assert viz.grid_label_zoom == pytest.approx(
            viz.grid_line_zoom + math.log2(GRID_LABEL_CELL_PX / GRID_LINE_CELL_PX)
        )
        assert self._label_layer(viz)["minzoom"] == viz.grid_label_zoom

    def test_with_no_cell_count_labels_keep_the_default_zoom(self, monkeypatch):
        monkeypatch.setattr(GRIDS["ecoregion_v001"], "id_count", None)
        viz = Map(**ANNUAL_VECTOR)
        assert viz.grid_label_zoom == GRID_LABEL_DEFAULT_ZOOM
        assert self._label_layer(viz)["minzoom"] == GRID_LABEL_DEFAULT_ZOOM


class TestDimensionLine:
    """`DimensionLine` -- a dataset's values across every value of one dimension, which is
    what the portal's map hover chart draws (CLARA damage across AEPs)."""

    DAMAGE: ClassVar[dict] = {
        "variable": "damage",
        "grid": "clara_grid_cell_v001",
        "time_unit": "decadal",
        "grid_cell": "8",
        "model_group_id": [500],
        "calendar_year": [2040],
    }

    @staticmethod
    def _data_url(viz):
        return viz.chart().to_dict()["data"]["url"]

    def test_chartable_dimensions_exclude_time_and_the_dataset(self):
        dims = chartable_dimensions("damage", "clara_grid_cell_v001", "decadal")
        assert "aep" in dims
        assert not {"calendar_year", "calendar_day", "variable", "grid", "time_unit", "model"} & set(dims)

    def test_the_x_dimension_filter_is_left_off_the_data_url(self):
        url = self._data_url(DimensionLine(**self.DAMAGE, x_dimension="aep", aep=[1.0]))
        assert "aep=" not in url
        assert "select=calendar_year%2Cgrid_cell%2Cvalue%2Caep" in url
        assert "x_dimension" not in url

    def test_other_filters_are_kept(self):
        url = self._data_url(DimensionLine(**self.DAMAGE, x_dimension="aep"))
        assert "model_group_id=500" in url
        assert "calendar_year=2040" in url

    def test_the_x_axis_is_in_the_dimensions_own_order(self):
        layer = DimensionLine(**self.DAMAGE, x_dimension="aep").chart().to_dict()["layer"][0]
        assert layer["encoding"]["x"]["sort"] == ["0.1", "0.2", "1", "2", "10", "20"]

    def test_a_compared_dimension_takes_a_stroke_channel(self):
        layer = DimensionLine(**self.DAMAGE, x_dimension="aep", asset_type=[1, 2]).chart().to_dict()["layer"][0]
        assert layer["encoding"]["strokeDash"]["field"] == "asset_type"

    def test_a_single_grid_cell_has_no_legend(self):
        layer = DimensionLine(**self.DAMAGE, x_dimension="aep").chart().to_dict()["layer"][0]
        assert layer["encoding"]["color"]["legend"] is None

    def test_several_grid_cells_keep_their_legend(self):
        params = {**self.DAMAGE, "grid_cell": "8,9"}
        layer = DimensionLine(**params, x_dimension="aep").chart().to_dict()["layer"][0]
        assert "legend" not in layer["encoding"]["color"]

    def test_a_missing_x_dimension_is_rejected(self):
        with pytest.raises(RequestError, match="requires an x_dimension"):
            DimensionLine(**self.DAMAGE).validate()

    @pytest.mark.parametrize("dimension", ["calendar_year", "grid_cell", "variable", "storm_id"])
    def test_a_dimension_the_dataset_cannot_chart_is_rejected(self, dimension):
        with pytest.raises(RequestError, match="is not a dimension of 'damage'"):
            DimensionLine(**self.DAMAGE, x_dimension=dimension).validate()

    def test_a_collapsed_x_dimension_is_rejected(self):
        viz = DimensionLine(
            **{**self.DAMAGE, "model_group_id": [500, 501]},
            x_dimension="model_group_id",
            analysis="diff",
            dimension="model_group_id",
            order="asc",
        )
        with pytest.raises(RequestError, match="collapses model_group_id"):
            viz.validate()


class TestCompactLayout:
    """A chart requested narrower than `COMPACT_WIDTH` -- the map's 352 x 240 hover popup --
    is laid out to read at that size, and one requested at panel size is left as it was."""

    HOVER: ClassVar[dict] = {"width": 352, "height": 240}
    ANNUAL: ClassVar[dict] = {**ANNUAL_VECTOR, "grid_cell": "1"}
    DAILY: ClassVar[dict] = {
        "variable": "sal",
        "grid": "hydro_compartment_v001",
        "time_unit": "daily",
        "grid_cell": "1",
    }
    DAMAGE: ClassVar[dict] = {
        "variable": "damage",
        "grid": "clara_grid_cell_v001",
        "time_unit": "decadal",
        "grid_cell": "8",
        "model_group_id": [500],
        "calendar_year": [2040],
    }
    VEG_SPECIES: ClassVar[dict] = {
        "variable": "veg_species",
        "grid": "veg_grid_cell_v001",
        "time_unit": "annual",
        "grid_cell": "-91.5,29.5",
    }

    @staticmethod
    def _layer(spec, mark):
        return next(layer for layer in spec["layer"] if layer["mark"]["type"] == mark)

    def test_only_a_narrow_chart_is_compact(self):
        assert TimeSeriesLine(**self.ANNUAL, **self.HOVER).compact
        assert not TimeSeriesLine(**self.ANNUAL).compact

    @pytest.mark.parametrize("cls", [TimeSeriesLine, StackedBar])
    def test_the_value_axis_is_titled_with_the_unit_alone(self, cls):
        spec = cls(**self.ANNUAL, **self.HOVER).chart().to_dict()
        layer = self._layer(spec, "line" if cls is TimeSeriesLine else "bar")
        assert layer["encoding"]["y"]["title"] == "mm/yr"
        assert "labelExpr" in layer["encoding"]["y"]["axis"]

    def test_a_variable_with_no_unit_has_no_value_axis_title(self):
        spec = SpeciesStackedBar(**self.VEG_SPECIES, **self.HOVER).chart().to_dict()
        assert self._layer(spec, "bar")["encoding"]["y"]["title"] is None

    def test_a_full_size_chart_keeps_its_value_axis_title(self):
        spec = TimeSeriesLine(**self.ANNUAL).chart().to_dict()
        y = self._layer(spec, "line")["encoding"]["y"]
        assert y["title"] == "Shallow Soil Factors (mm/yr)"
        assert "labelExpr" not in y["axis"]

    def test_legends_go_underneath(self):
        spec = TimeSeriesLine(**self.ANNUAL, **self.HOVER).chart().to_dict()
        assert spec["config"]["legend"]["orient"] == "bottom"
        assert "legend" not in TimeSeriesLine(**self.ANNUAL).chart().to_dict()["config"]

    def test_a_single_grid_cell_line_has_no_legend(self):
        spec = TimeSeriesLine(**self.ANNUAL).chart().to_dict()
        assert self._layer(spec, "line")["encoding"]["color"]["legend"] is None

    def test_a_flat_series_at_zero_gets_a_domain(self):
        spec = TimeSeriesLine(**self.ANNUAL).chart().to_dict()
        domain_max = self._layer(spec, "line")["encoding"]["y"]["scale"]["domainMax"]["expr"]
        assert domain_max.endswith("[1] || (extent(pluck(data('ssf'), 'value'))[0] ? 0 : 1)")

    def test_a_point_with_no_neighbor_is_always_shown(self):
        spec = TimeSeriesLine(**self.ANNUAL).chart().to_dict()
        points = self._layer(spec, "point")
        assert {w["op"] for w in points["transform"][-1]["window"]} == {"lag", "lead"}
        assert "previous_value" in points["encoding"]["opacity"]["condition"][1]["test"]

    @pytest.mark.parametrize("cls", [TimeSeriesLine, StackedBar])
    def test_a_compact_daily_chart_has_no_overview(self, cls):
        compact = cls(**self.DAILY, **self.HOVER).chart().to_dict()
        assert "vconcat" not in compact
        assert compact["autosize"]["type"] == "fit"
        assert "datetime(2025, 0, 1)" in compact["transform"][-1]["filter"]
        assert "vconcat" in cls(**self.DAILY).chart().to_dict()

    def test_a_full_size_annual_line_spaces_its_ticks_by_width(self):
        axis = self._layer(TimeSeriesLine(**self.ANNUAL).chart().to_dict(), "line")["encoding"]["x"]["axis"]
        assert axis["tickCount"] == {"expr": "ceil(width / 80)"}
        assert axis["labelSeparation"] > 0
        # A compact chart keeps its tick a decade; a daily one sits in a vconcat, which has
        # no `width` signal for the expression to read.
        compact = self._layer(TimeSeriesLine(**self.ANNUAL, **self.HOVER).chart().to_dict(), "line")
        assert compact["encoding"]["x"]["axis"]["tickCount"] == {"interval": "year", "step": 10}
        daily = TimeSeriesLine(**self.DAILY).chart().to_dict()["vconcat"][0]
        assert "tickCount" not in self._layer(daily, "line")["encoding"]["x"]["axis"]

    def test_a_compact_annual_bar_labels_the_decades(self):
        spec = StackedBar(**self.ANNUAL, **self.HOVER).chart().to_dict()
        axis = self._layer(spec, "bar")["encoding"]["x"]["axis"]
        assert "% 10 == 0" in axis["labelExpr"]
        assert axis["labelAngle"] == 0

    def test_long_dimension_labels_are_angled_when_compact(self):
        spec = DimensionLine(**self.DAMAGE, x_dimension="asset_type", **self.HOVER).chart().to_dict()
        assert spec["layer"][0]["encoding"]["x"]["axis"] == {"labelAngle": -40, "labelLimit": 80}
        spec = DimensionLine(**self.DAMAGE, x_dimension="asset_type").chart().to_dict()
        assert spec["layer"][0]["encoding"]["x"]["axis"] == {"labelAngle": 0}

    def test_short_dimension_labels_stay_upright(self):
        spec = DimensionLine(**self.DAMAGE, x_dimension="aep", **self.HOVER).chart().to_dict()
        assert spec["layer"][0]["encoding"]["x"]["axis"] == {"labelAngle": 0}

    def test_a_compact_species_legend_shows_codes(self):
        spec = SpeciesStackedBar(**self.VEG_SPECIES, **self.HOVER).chart().to_dict()
        legend = self._layer(spec, "bar")["encoding"]["color"]["legend"]
        assert legend["labelExpr"].startswith("split(")
        assert legend["title"] is None
        assert spec["config"]["legend"]["columns"] == 5

    def test_supports_compact_excludes_sediment_dynamics_alone(self):
        assert SedimentDynamics.Meta.supports_compact is False
        assert all(getattr(cls.Meta, "supports_compact", True) for cls in [TimeSeriesLine, StackedBar, DimensionLine])
