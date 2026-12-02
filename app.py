"""
app.py - Streamlit front end for the Automated EDA Report Generator.
Run with:  streamlit run app.py
"""
import pandas as pd
import streamlit as st

import eda_engine as eda

st.set_page_config(page_title="Automated EDA Report Generator", page_icon="📊", layout="wide")
st.title("📊 Automated EDA Report Generator")
st.caption("Upload a CSV or Excel file and get instant data quality checks, statistics, charts and insights.")

# ---------------- Sidebar ----------------
with st.sidebar:
    st.header("Upload data")
    uploaded = st.file_uploader("CSV or Excel file", type=["csv", "xlsx", "xls"])
    use_sample = st.checkbox("Use sample dataset", value=False)
    corr_threshold = st.slider("Strong correlation threshold", 0.5, 0.95, 0.7, 0.05)
    st.markdown("---")
    st.caption("Tip: your data is processed in memory and never stored.")


@st.cache_data(show_spinner=False)
def _load(file_bytes, name):
    import io
    return eda.auto_parse_dates(eda.load_data(io.BytesIO(file_bytes), name))


df = None
if uploaded is not None:
    try:
        df = _load(uploaded.getvalue(), uploaded.name)
    except Exception as e:  # noqa: BLE001
        st.error(f"Could not read the file: {e}")
elif use_sample:
    df = eda.auto_parse_dates(pd.read_csv("sample_data/sample_sales.csv"))

if df is None:
    st.info("👈 Upload a file or tick 'Use sample dataset' to begin.")
    st.stop()

numeric, categorical, dates = eda.split_columns(df)

# ---------------- Tabs ----------------
tab_over, tab_ins, tab_qual, tab_num, tab_cat, tab_corr, tab_time, tab_export = st.tabs(
    ["Overview", "Insights", "Data quality", "Numeric", "Categorical", "Correlation", "Time trends", "Export"]
)

with tab_over:
    ov = eda.overview(df)
    c = st.columns(5)
    c[0].metric("Rows", f"{ov['rows']:,}")
    c[1].metric("Columns", ov["columns"])
    c[2].metric("Duplicates", f"{ov['duplicate_rows']:,}")
    c[3].metric("Missing cells %", f"{ov['missing_pct']}%")
    c[4].metric("Memory (MB)", ov["memory_mb"])
    st.subheader("Preview")
    st.dataframe(df.head(50), use_container_width=True)

with tab_ins:
    st.subheader("Automatic insights")
    for line in eda.generate_insights(df):
        st.markdown(f"- {line}")

with tab_qual:
    st.subheader("Column quality")
    st.dataframe(eda.quality_table(df), use_container_width=True)
    fig = eda.fig_missing(df)
    if fig is not None:
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.success("No missing values.")

with tab_num:
    if not numeric:
        st.warning("No numeric columns found.")
    else:
        st.subheader("Summary statistics")
        st.dataframe(eda.numeric_summary(df), use_container_width=True)
        st.subheader("Outliers (IQR rule)")
        st.dataframe(eda.outlier_table(df), use_container_width=True)
        col = st.selectbox("Pick a column to plot", numeric)
        st.plotly_chart(eda.fig_distribution(df, col), use_container_width=True)

with tab_cat:
    if not categorical:
        st.warning("No categorical columns found.")
    else:
        col = st.selectbox("Pick a categorical column", categorical)
        st.plotly_chart(eda.fig_categorical(df, col), use_container_width=True)
        st.dataframe(eda.categorical_summary(df)[col], use_container_width=True)

with tab_corr:
    fig = eda.fig_corr(df)
    if fig is None:
        st.warning("Need at least two numeric columns.")
    else:
        st.plotly_chart(fig, use_container_width=True)
        st.subheader("Strong correlations")
        st.dataframe(eda.strong_correlations(df, corr_threshold), use_container_width=True)

with tab_time:
    if not dates or not numeric:
        st.info("Needs at least one date column and one numeric column.")
    else:
        d = st.selectbox("Date column", dates)
        v = st.selectbox("Value column", numeric)
        st.plotly_chart(eda.fig_time_trend(df, d, v), use_container_width=True)

with tab_export:
    st.subheader("Download full report")
    title = st.text_input("Report title", "Automated EDA Report")
    report = eda.build_html_report(df, title)
    st.download_button("⬇️ Download HTML report", report, file_name="eda_report.html", mime="text/html")
    st.download_button("⬇️ Download quality table (CSV)", eda.quality_table(df).to_csv(), file_name="data_quality.csv")
