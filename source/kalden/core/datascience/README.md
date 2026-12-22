# Data science — `kalden.core.datascience`

Reusable helpers for tabular data, engineering time series, numeric conversion
and interactive inspection of geospatial data.

## Modules

| Module | Entry points | Purpose |
| --- | --- | --- |
| [`pandas.py`](pandas.py) | `SeriesUtils`, `DateTimeIndexUtils`, `DataFrameUtils` | Time-series cleaning, index diagnostics, interpolation, resampling, volume integration and plotting |
| [`generic.py`](generic.py) | `is_numeric()` | Recognize numeric values and numeric strings |
| [`validation.py`](validation.py) | `parse_boolean()`, `parse_finite_float()` | Consistent scalar parsing and validation |
| [`geopandas.py`](geopandas.py) | `GeoDataFrameViewer` | Interactive inspection of one GeoDataFrame in Folium |

The pandas module also exposes function-style wrappers such as
`df_resample()`, `df_compute_volume()` and `series_fill_gaps()`.

## Cleaning and numeric validation

```python
import pandas as pd
from kalden.core.datascience.pandas import DataFrameUtils, SeriesUtils
from kalden.core.datascience.validation import parse_boolean, parse_finite_float

df = pd.DataFrame({"asset_id": ["A", "B"], "value": ["1 234,5", "2,5"]})
clean = DataFrameUtils.convert_numeric_like_columns(
    df, exclude=["asset_id"], normalize_numeric_strings=True,
    decimal_separator=",",
)

filled = SeriesUtils.fill_gaps(pd.Series([1.0, None, 3.0]), max_gap=1)
print(parse_boolean("true"), parse_finite_float("3.5"))
```

Numeric-like conversion promotes a column only when the nonempty values can
all be converted. Use the appropriate decimal-separator setting for the data;
an inferred mixed separator can be ambiguous. Exclude identifiers explicitly
to avoid losing leading zeros or changing their type.
`parse_finite_float()` returns `None` for invalid or nonfinite input and rejects
booleans as numeric values.

## Time-series analysis

| Task | Helper |
| --- | --- |
| Inspect duplicated timestamps and missing values | `duplicated_index_counts()`, `check_duplicates()`, `nan_summary()` |
| Inspect sampling intervals | `time_index_summary()`, `DateTimeIndexUtils.detect_frequency()` |
| Align two input tables | `crop_to_common_index()` |
| Fill missing data | `SeriesUtils.fill_gaps()`, `SeriesUtils.recycle_gaps()` |
| Interpolate or change resolution | `resample()`, `smart_resample()`, `reindex_to_hourly()` |
| Duplicate yearly time series | `duplicate_year()` (explicit leap-day policy) |
| Integrate discharge time series | `compute_volume()` |
| Split values among columns | `split_column_by_distribution()`, `split_column_equally()` |
| Plot selected series | `plot()` with Plotly or Matplotlib |

The unnamed methods in this table belong to `DataFrameUtils`. Time-indexed
operations expect pandas datetime indexes where applicable. Check data gaps,
duplicate timestamps, time zones and sampling assumptions before resampling
or integrating.

```python
from kalden.core.datascience.pandas import DataFrameUtils
import pandas as pd

df = pd.DataFrame(
    {"Q": [10.0, 12.0, 8.0]},
    index=pd.date_range("2026-01-01", periods=3, freq="h"),
)
summary = DataFrameUtils.time_index_summary(df)
hourly = DataFrameUtils.smart_resample(df, target_freq="h")
volume, totals = DataFrameUtils.compute_volume(df, "Q", unit="l/s", method="step")
print(totals)  # m³ by input column
```

### Discharge-volume integration

`compute_volume()` returns a tuple: a DataFrame with `volume_m3` and
`cumulative_volume_m3` column groups, and a Series with the total volume per
discharge column. It accepts one column, several columns, or `None` for all
columns. Supported discharge units are `m3/s` and `l/s`.

The `step` method assumes the measured flow persists until the next timestamp;
the last point contributes no additional interval. The `trapezoidal` method
integrates between consecutive samples using their mean flow, with no
extrapolation before the first timestamp or after the last.

## View a GeoDataFrame

Install the mapping extra from the repository root:

```bash
python -m pip install ".[maps]"
```

```python
import geopandas as gpd
from kalden.core.datascience.geopandas import GeoDataFrameViewer

gdf = gpd.read_file("network.gpkg", layer="nodes")
viewer = GeoDataFrameViewer(gdf)
m = viewer.create_map(tooltip=True)
# In Jupyter, display m; viewer.show() opens a temporary HTML map.
```

The viewer supports thematic coloring, tooltips and popups; `cleanup()`
removes its temporary HTML file if created. Use the [spatial maps module](../spatial/README.md#interactive-multilayer-maps)
for reusable multi-layer exports.

[Back to core](../README.md) · [Back to Kalden](../../../../README.md)
