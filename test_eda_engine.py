import io

import numpy as np
import pandas as pd
import pytest

import eda_engine as eda


@pytest.fixture
def df():
    x = list(range(99)) + [1000]                    # one clear outlier
    return pd.DataFrame(
        {
            "id": [f"A{i}" for i in range(100)],
            "x": x,
            "y": [2 * v for v in x],                # perfectly correlated with x
            "cat": ["a"] * 90 + ["b"] * 10,
            "when": pd.date_range("2024-01-01", periods=100),
            "gap": [np.nan] * 40 + [1.0] * 60,      # 40% missing
        }
    )


def test_split_columns(df):
    num, cat, dt = eda.split_columns(df)
    assert set(num) == {"x", "y", "gap"}
    assert dt == ["when"]
    assert "cat" in cat


def test_overview_counts(df):
    ov = eda.overview(df)
    assert ov["rows"] == 100
    assert ov["missing_cells"] == 40
    assert ov["duplicate_rows"] == 0


def test_duplicates_detected(df):
    dup = pd.concat([df, df.head(5)])
    assert eda.overview(dup)["duplicate_rows"] == 5


def test_outlier_detected(df):
    out = eda.outlier_table(df).set_index("column")
    assert out.loc["x", "outliers"] >= 1


def test_strong_correlation(df):
    pairs = eda.strong_correlations(df, 0.5)
    assert {"x", "y"} == set(pairs.iloc[0][["feature_1", "feature_2"]])


def test_quality_table_missing_pct(df):
    q = eda.quality_table(df)
    assert q.loc["gap", "missing_%"] == 40.0


def test_insights_flag_missing_and_idlike(df):
    text = " ".join(eda.generate_insights(df))
    assert "gap" in text
    assert "ID-like" in text


def test_auto_parse_dates():
    d = pd.DataFrame({"d": ["2024-01-01", "2024-02-01", "2024-03-01"], "t": ["a", "b", "c"]})
    out = eda.auto_parse_dates(d)
    assert pd.api.types.is_datetime64_any_dtype(out["d"])
    assert not pd.api.types.is_datetime64_any_dtype(out["t"])


def test_load_csv_and_bad_type():
    buf = io.BytesIO(b"a,b\n1,2\n3,4\n")
    assert eda.load_data(buf, "f.csv").shape == (2, 2)
    with pytest.raises(ValueError):
        eda.load_data(io.BytesIO(b""), "f.txt")


def test_edge_case_empty_numeric():
    d = pd.DataFrame({"a": ["x", "y"]})
    assert eda.numeric_summary(d).empty
    assert eda.correlation_matrix(d).empty
    assert eda.generate_insights(d)  # still produces output
