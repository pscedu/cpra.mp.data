import json
from functools import cached_property
from typing import final

import altair as alt
import polars as pl

from cpra.mp.data.analysis.request.errors import RequestError
from cpra.mp.data.dimensions import DIMENSIONS
from cpra.mp.data.utils import required_columns
from cpra.mp.data.visualizations.base import DatasetVisualization
from cpra.mp.data.visualizations.display import display_number_format

TIME_COLUMNS = ("calendar_year", "calendar_day")
# Channels a compared dimension can take, in order, as in `TimeSeriesLine`.
COMPARE_CHANNELS = [alt.StrokeDash, alt.Opacity, alt.StrokeWidth]


def chartable_dimensions(variable, grid, time_unit):
    """The dimensions a `DimensionLine` can put on its x axis for a dataset: every one the
    dataset requires, less the time columns (that is `TimeSeriesLine`'s chart) and the
    dataset/metadata dimensions, which are fixed by the request rather than stepped through.
    """
    df = pl.DataFrame({"variable": variable, "time_unit": time_unit, "grid": grid})
    return [
        column
        for column in required_columns(df, include_dataset=False, include_metadata=False)
        if column not in TIME_COLUMNS
    ]


class DimensionLine(DatasetVisualization):
    """Line chart of a dataset's values across every value of one of its dimensions, e.g.
    CLARA damage across annual exceedance probabilities.

    The dimension is the `x_dimension` render option. Its own filter, if the caller sent
    one, is dropped from the data URL so that every value comes back -- that is what lets a
    client reuse the map's request for this chart unchanged. Every other dimension is
    filtered as usual, and one given several values is compared across with a stroke
    channel, as `TimeSeriesLine` does.
    """

    @final
    class Meta:
        name = "dimension-line"
        label = "Dimension Line"
        type = "dataset"
        max_grid_cells = 10
        # The x axis is a dimension rather than time, so an analysis that collapses the
        # time column leaves this chart something to draw.
        time_axis = False
        dimension_axis = True

    @cached_property
    def x_dimension(self):
        return self.params.get("x_dimension")

    def validate(self):
        super().validate()
        if not self.x_dimension:
            raise RequestError(f"visualization {self.Meta.name!r} requires an x_dimension parameter")
        if self.variable is None:
            raise RequestError(
                f"visualization {self.Meta.name!r} needs a result with a single variable to find its "
                "dimensions; this analysis has none"
            )
        allowed = chartable_dimensions(self.variable.name, self.grid.name, self.time_unit)
        if self.x_dimension not in allowed:
            raise RequestError(
                f"x_dimension {self.x_dimension!r} is not a dimension of {self.variable.name!r}; "
                f"choose one of {', '.join(allowed) or '(none)'}"
            )
        resolved = self.resolved_analysis
        if resolved is not None and self.x_dimension in resolved.collapsed_dimensions:
            raise RequestError(
                f"analysis {self._analysis_name!r} collapses {self.x_dimension}, so there is nothing "
                "left to plot it against"
            )

    @cached_property
    def _collapsed(self):
        resolved = self.resolved_analysis
        return set(resolved.collapsed_dimensions) if resolved is not None else set()

    @cached_property
    def compare_dimensions(self):
        """Dimensions given several values, other than the x axis, that each get a stroke
        channel -- as many as there are channels for."""
        dimensions = {
            d: self.params[d]
            for d in DIMENSIONS
            if d != self.x_dimension
            and isinstance(self.params.get(d), (list, tuple))
            and len(self.params[d]) > 1
            and d not in self._collapsed
        }
        return dict(list(dimensions.items())[: len(COMPARE_CHANNELS)])

    @cached_property
    def has_time_column(self):
        return self.time_column not in self._collapsed

    @cached_property
    def data_source(self):
        """Every value of the x dimension: its own filter is left off the URL."""
        variable = self.variable.name if self.variable is not None else None
        params = {key: value for key, value in self.source_params.items() if key not in (self.x_dimension, "select")}
        select = [self.time_column, "grid_cell", "value", self.x_dimension, *self.compare_dimensions]

        parse = {"value": "number"}
        if self.grid.grid_type == "vector":
            parse["grid_cell"] = "number"
        parse[self.time_column] = "date:%Y-%m-%d" if self.time_column == "calendar_day" else "number"
        if DIMENSIONS[self.x_dimension].dtype.is_numeric():
            parse[self.x_dimension] = "number"

        return self.get_data_source(
            variable, self.grid.name, self.time_unit, parse=parse, select=",".join(select), **params
        )

    @cached_property
    def x_values(self):
        """`(value, label)` per value of the x dimension in display order, or `None` for a
        dimension whose values aren't enumerated."""
        values = DIMENSIONS[self.x_dimension].values
        if values is None:
            return None
        return list(zip(values["value"].to_list(), values["label"].to_list()))

    def chart(self):
        """Build the visualization using Altair."""
        x_dim = self.x_dimension
        dimension = DIMENSIONS[x_dim]

        grid_cell_label_df = pl.DataFrame({"grid_cell": self.grid_cells, "grid_cell_label": self.grid_cell_labels})

        base = self.get_base_chart(self.data_source, self.time_column, date_column=None).transform_lookup(
            "grid_cell",
            from_=alt.LookupData(grid_cell_label_df, "grid_cell", ["grid_cell_label"]),
        )

        # Labels by loose equality rather than a lookup, for the reason `TimeSeriesLine`
        # gives: a lookup keys on `String(value)`, and `1.0` from JSON is "1" where the CSV
        # might say "1.0".
        if self.x_values is not None:
            label_expr = (
                " : ".join(
                    f"datum.{x_dim} == {json.dumps(value)} ? {json.dumps(label)}" for value, label in self.x_values
                )
                + f" : toString(datum.{x_dim})"
            )
            base = base.transform_calculate(x_label=label_expr)
            x = alt.X("x_label:N", sort=[label for _, label in self.x_values])
            x_tooltip = alt.Tooltip("x_label:N", title=dimension.label)
        else:
            x = alt.X(f"{x_dim}:O", sort="ascending")
            x_tooltip = alt.Tooltip(f"{x_dim}:O", title=dimension.label)

        # A compact chart has no room for long value labels side by side, so it angles them
        # and cuts them short; the tooltip still names the value in full.
        long_labels = self.x_values is not None and max(len(label) for _, label in self.x_values) > 8
        if self.compact and long_labels:
            x_axis = alt.Axis(labelAngle=-40, labelLimit=80)
        else:
            x_axis = alt.Axis(labelAngle=0)

        encodings = [
            x.title(dimension.label).axis(x_axis),
            alt.Y("value:Q", axis=self.value_axis).title(self.value_axis_title),
            # One grid cell (a map hover) needs no key, and a legend would take a good part
            # of a small chart's width.
            alt.Color("grid_cell_label:N")
            .title(self.grid.label)
            .scale(domain=self.grid_cell_labels, range=self.grid_cell_colors)
            .legend(None if len(self.grid_cells) == 1 else alt.Undefined),
        ] + [COMPARE_CHANNELS[i](f"{d}:N").title(DIMENSIONS[d].label) for i, d in enumerate(self.compare_dimensions)]
        tooltips = [
            alt.Tooltip("grid_cell_label:N", title=self.grid.label),
            x_tooltip,
            *(alt.Tooltip(f"{d}:N", title=DIMENSIONS[d].label) for d in self.compare_dimensions),
            alt.Tooltip("value:Q", title=self.variable_label, format=display_number_format(self.variable)),
        ]
        # Several years in the response (none filtered, or several) are drawn as separate
        # lines rather than one line zigzagging between them.
        if self.has_time_column:
            encodings.append(alt.Detail(f"{self.time_column}:N"))
            tooltips.insert(1, self.get_time_tooltip(self.time_column))

        line = base.mark_line().encode(*encodings).properties(title=self.title_params)
        points = base.mark_point(filled=True, size=40).encode(*encodings, tooltip=tooltips)
        layer = [line, points]

        resolved = self.resolved_analysis
        if resolved is not None and resolved.result_kind == "difference":
            layer.insert(0, base.mark_rule(color="lightGray", size=2).encode(y=alt.datum(0)))

        return self.size_to_container(alt.layer(*layer))
