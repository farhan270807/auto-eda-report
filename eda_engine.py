"""
eda_engine.py
Core logic for the Automated EDA Report Generator.
Analysis functions need only pandas/numpy. Plotting functions import plotly lazily.
"""
from __future__ import annotations

import html
import warnings
from datetime import datetime

import numpy as np
import pandas as pd


# --------------------------------------------------------------------------
# 1. Loading
# --------------------------------------------------------------------------
def load_data(file, filename: str) -> pd.DataFrame:
    """Load CSV or Excel into a DataFrame."""
    name = filename.lower()
    if name.endswith(".csv"):
        try:
            return pd.read_csv(file)
        except UnicodeDecodeError:
            file.seek(0)
            return pd.read_csv(file, encoding="latin-1")
    if name.endswith((".xlsx", ".xls")):
        return pd.read_excel(file)
    raise ValueError("Unsupported file type. Upload a .csv, .xlsx or .xls file.")


def split_columns(df: pd.DataFrame):
    """Return (numeric, categorical, datetime) column lists."""
    numeric = df.select_dtypes(include="number").columns.tolist()
    datetime_cols = df.select_dtypes(include=["datetime", "datetimetz"]).columns.tolist()
    categorical = [c for c in df.columns if c not in numeric + datetime_cols]
    return numeric, categorical, datetime_cols


def auto_parse_dates(df: pd.DataFrame) -> pd.DataFrame:
    """Convert text columns that look like dates into datetime."""
    df = df.copy()
    for col in df.select_dtypes(include=["object", "string"]).columns:
        sample = df[col].dropna().astype(str).head(50)
        if sample.empty:
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            parsed = pd.to_datetime(sample, errors="coerce")
            if parsed.notna().mean() > 0.9:
                df[col] = pd.to_datetime(df[col], errors="coerce")
    return df


# --------------------------------------------------------------------------
# 2. Analysis
# --------------------------------------------------------------------------
def overview(df: pd.DataFrame) -> dict:
    numeric, categorical, dates = split_columns(df)
    return {
        "rows": len(df),
        "columns": df.shape[1],
        "numeric_cols": len(numeric),
        "categorical_cols": len(categorical),
        "datetime_cols": len(dates),
        "duplicate_rows": int(df.duplicated().sum()),
        "missing_cells": int(df.isna().sum().sum()),
        "missing_pct": float(round(df.isna().sum().sum() / max(df.size, 1) * 100, 2)),
        "memory_mb": float(round(df.memory_usage(deep=True).sum() / 1024**2, 2)),
    }


def quality_table(df: pd.DataFrame) -> pd.DataFrame:
    """Per-column data quality summary."""
    out = pd.DataFrame(
        {
            "dtype": df.dtypes.astype(str),
            "missing": df.isna().sum(),
            "missing_%": (df.isna().mean() * 100).round(2),
            "unique": df.nunique(),
        }
    )
    out["unique_%"] = (out["unique"] / max(len(df), 1) * 100).round(2)
    return out.sort_values("missing_%", ascending=False)


def numeric_summary(df: pd.DataFrame) -> pd.DataFrame:
    numeric, _, _ = split_columns(df)
    if not numeric:
        return pd.DataFrame()
    desc = df[numeric].describe().T
    desc["skew"] = df[numeric].skew().round(2)
    desc["missing"] = df[numeric].isna().sum()
    return desc.round(3)


def outlier_table(df: pd.DataFrame) -> pd.DataFrame:
    """IQR-based outlier counts per numeric column."""
    numeric, _, _ = split_columns(df)
    rows = []
    for col in numeric:
        s = df[col].dropna()
        if s.empty:
            continue
        q1, q3 = s.quantile([0.25, 0.75])
        iqr = q3 - q1
        low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        n_out = int(((s < low) | (s > high)).sum())
        rows.append(
            {
                "column": col,
                "lower_bound": round(low, 3),
                "upper_bound": round(high, 3),
                "outliers": n_out,
                "outlier_%": round(n_out / len(s) * 100, 2),
            }
        )
    return pd.DataFrame(rows).sort_values("outlier_%", ascending=False) if rows else pd.DataFrame()


def correlation_matrix(df: pd.DataFrame) -> pd.DataFrame:
    numeric, _, _ = split_columns(df)
    return df[numeric].corr().round(3) if len(numeric) >= 2 else pd.DataFrame()


def strong_correlations(df: pd.DataFrame, threshold: float = 0.7) -> pd.DataFrame:
    corr = correlation_matrix(df)
    if corr.empty:
        return pd.DataFrame(columns=["feature_1", "feature_2", "correlation"])
    pairs = []
    cols = corr.columns
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            val = corr.iloc[i, j]
            if pd.notna(val) and abs(val) >= threshold:
                pairs.append((cols[i], cols[j], val))
    out = pd.DataFrame(pairs, columns=["feature_1", "feature_2", "correlation"])
    return out.reindex(out["correlation"].abs().sort_values(ascending=False).index)


def categorical_summary(df: pd.DataFrame, top_n: int = 5) -> dict:
    _, categorical, _ = split_columns(df)
    result = {}
    for col in categorical:
        vc = df[col].value_counts(dropna=True).head(top_n)
        result[col] = pd.DataFrame(
            {"value": vc.index.astype(str), "count": vc.values,
             "share_%": (vc.values / max(df[col].notna().sum(), 1) * 100).round(2)}
        )
    return result


# --------------------------------------------------------------------------
# 3. Automatic insights (rule-based, no API needed)
# --------------------------------------------------------------------------
def generate_insights(df: pd.DataFrame) -> list[str]:
    insights: list[str] = []
    ov = overview(df)
    numeric, categorical, _ = split_columns(df)

    insights.append(f"The dataset has {ov['rows']:,} rows and {ov['columns']} columns "
                    f"({ov['numeric_cols']} numeric, {ov['categorical_cols']} categorical).")

    if ov["duplicate_rows"]:
        insights.append(f"{ov['duplicate_rows']:,} duplicate rows found; consider dropping them.")
    else:
        insights.append("No duplicate rows found.")

    q = quality_table(df)
    heavy = q[q["missing_%"] > 30]
    if not heavy.empty:
        insights.append("Columns with over 30% missing values: " + ", ".join(heavy.index) +
                        ". Consider dropping or carefully imputing them.")
    some = q[(q["missing_%"] > 0) & (q["missing_%"] <= 30)]
    if not some.empty:
        insights.append("Columns with minor missing values: " + ", ".join(some.index[:6]) + ".")
    if q["missing"].sum() == 0:
        insights.append("No missing values detected.")

    const = q[q["unique"] <= 1].index.tolist()
    if const:
        insights.append("Constant columns (no information): " + ", ".join(const) + ".")

    id_like = [c for c in df.columns if q.loc[c, "unique_%"] > 95 and c in categorical]
    if id_like:
        insights.append("Likely ID-like columns (almost all unique): " + ", ".join(id_like) +
                        ". Exclude them from modeling.")

    if numeric:
        skew = df[numeric].skew().abs().sort_values(ascending=False)
        skewed = skew[skew > 1].index.tolist()
        if skewed:
            insights.append("Highly skewed numeric columns: " + ", ".join(skewed[:5]) +
                            ". A log transform may help.")
        out = outlier_table(df)
        if not out.empty and out.iloc[0]["outlier_%"] > 5:
            top = out.iloc[0]
            insights.append(f"'{top['column']}' has {top['outlier_%']}% outliers (IQR rule). Investigate them.")

    strong = strong_correlations(df, 0.7)
    for _, r in strong.head(3).iterrows():
        direction = "positively" if r["correlation"] > 0 else "negatively"
        insights.append(f"'{r['feature_1']}' and '{r['feature_2']}' are strongly {direction} "
                        f"correlated (r = {r['correlation']:.2f}).")

    for col in categorical:
        s = df[col].value_counts(normalize=True)
        if len(s) > 1 and s.iloc[0] > 0.8 and df[col].nunique() <= 20:
            insights.append(f"'{col}' is dominated by '{s.index[0]}' ({s.iloc[0]*100:.0f}% of rows); class imbalance possible.")
    return insights


# --------------------------------------------------------------------------
# 4. Plots (plotly, imported lazily)
# --------------------------------------------------------------------------
def fig_missing(df: pd.DataFrame):
    import plotly.express as px
    q = quality_table(df)
    q = q[q["missing"] > 0]
    if q.empty:
        return None
    fig = px.bar(q.reset_index(), x="index", y="missing_%", title="Missing values by column (%)",
                 labels={"index": "column"})
    return fig


def fig_distribution(df: pd.DataFrame, col: str):
    import plotly.express as px
    return px.histogram(df, x=col, marginal="box", nbins=40, title=f"Distribution of {col}")


def fig_categorical(df: pd.DataFrame, col: str, top_n: int = 10):
    import plotly.express as px
    vc = df[col].value_counts().head(top_n).reset_index()
    vc.columns = [col, "count"]
    return px.bar(vc, x=col, y="count", title=f"Top {top_n} values of {col}")


def fig_corr(df: pd.DataFrame):
    import plotly.express as px
    corr = correlation_matrix(df)
    if corr.empty:
        return None
    return px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r",
                     zmin=-1, zmax=1, title="Correlation heatmap")


def fig_time_trend(df: pd.DataFrame, date_col: str, value_col: str):
    import plotly.express as px
    tmp = df[[date_col, value_col]].dropna().sort_values(date_col)
    tmp = tmp.set_index(date_col)[value_col].resample("M").mean().reset_index()
    return px.line(tmp, x=date_col, y=value_col, title=f"Monthly average of {value_col}")


# --------------------------------------------------------------------------
# 5. HTML report
# --------------------------------------------------------------------------
def _table_html(df: pd.DataFrame) -> str:
    return df.to_html(classes="tbl", border=0, na_rep="-") if not df.empty else "<p>No data.</p>"


def build_html_report(df: pd.DataFrame, title: str = "Automated EDA Report") -> str:
    """Build a standalone, shareable HTML report."""
    numeric, categorical, dates = split_columns(df)
    ov = overview(df)

    figs = []
    f = fig_missing(df)
    if f is not None:
        figs.append(f)
    for col in numeric[:6]:
        figs.append(fig_distribution(df, col))
    for col in categorical[:4]:
        if df[col].nunique() <= 50:
            figs.append(fig_categorical(df, col))
    f = fig_corr(df)
    if f is not None:
        figs.append(f)

    fig_html = "".join(
        fig.to_html(full_html=False, include_plotlyjs="cdn" if i == 0 else False)
        for i, fig in enumerate(figs)
    )

    cards = "".join(
        f"<div class='card'><div class='n'>{v}</div><div class='l'>{k.replace('_', ' ')}</div></div>"
        for k, v in ov.items()
    )
    insights = "".join(f"<li>{html.escape(i)}</li>" for i in generate_insights(df))
    cat_html = "".join(
        f"<h4>{html.escape(str(c))}</h4>{_table_html(t)}" for c, t in categorical_summary(df).items()
    )

    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>{html.escape(title)}</title>
<style>
body{{font-family:Segoe UI,Arial,sans-serif;max-width:1100px;margin:30px auto;padding:0 20px;color:#222}}
h1{{border-bottom:3px solid #4f46e5;padding-bottom:8px}} h2{{margin-top:36px;color:#4f46e5}}
.cards{{display:flex;flex-wrap:wrap;gap:12px}} .card{{background:#f4f4ff;border-radius:8px;padding:14px 18px;min-width:120px}}
.n{{font-size:22px;font-weight:700}} .l{{font-size:12px;color:#555;text-transform:capitalize}}
.tbl{{border-collapse:collapse;font-size:13px;margin-bottom:16px}} .tbl th,.tbl td{{padding:6px 10px;border-bottom:1px solid #ddd;text-align:right}}
.tbl th:first-child,.tbl td:first-child{{text-align:left}} li{{margin:6px 0}} .foot{{margin-top:40px;font-size:12px;color:#777}}
</style></head><body>
<h1>{html.escape(title)}</h1>
<p>Generated on {datetime.now():%d %b %Y, %H:%M}</p>
<h2>1. Overview</h2><div class="cards">{cards}</div>
<h2>2. Key insights</h2><ul>{insights}</ul>
<h2>3. Data quality</h2>{_table_html(quality_table(df))}
<h2>4. Numeric summary</h2>{_table_html(numeric_summary(df))}
<h2>5. Outliers (IQR rule)</h2>{_table_html(outlier_table(df))}
<h2>6. Strong correlations (|r| &ge; 0.7)</h2>{_table_html(strong_correlations(df))}
<h2>7. Categorical columns</h2>{cat_html or "<p>No categorical columns.</p>"}
<h2>8. Visualizations</h2>{fig_html}
<p class="foot">Created with the Automated EDA Report Generator.</p>
</body></html>"""
