# 📊 Automated EDA Report Generator

Upload any CSV or Excel file and instantly get a complete exploratory data analysis: data quality checks, summary statistics, outlier detection, correlations, interactive charts, plain-English insights, and a downloadable HTML report.

> **Live demo:** _add your Streamlit Cloud link here_

## Why I built it
Exploratory analysis is repetitive: the same checks for missing values, duplicates, skew and outliers on every new dataset. This tool automates that first pass so an analyst can reach real insights faster.

## Features
- **Smart loading**: CSV/Excel, encoding fallback, automatic date detection
- **Data quality**: missing values, duplicates, constant and ID-like columns
- **Statistics**: describe table plus skewness per numeric column
- **Outliers**: IQR-rule detection with bounds and percentages
- **Correlation**: heatmap and a ranked list of strongly correlated pairs
- **Categorical analysis**: top values and shares
- **Time trends**: monthly averages for any date + numeric column
- **Auto insights**: rule-based findings written in plain English
- **Export**: standalone HTML report (shareable with non-technical stakeholders)

## Tech stack
Python, pandas, NumPy, Plotly, Streamlit

## Project structure
```
auto-eda-report/
├── app.py              # Streamlit UI
├── eda_engine.py       # All analysis logic (UI-independent, testable)
├── make_sample_data.py # Generates a messy demo dataset
├── sample_data/        # Demo CSV
└── requirements.txt
```

## Run locally
```bash
pip install -r requirements.txt
python make_sample_data.py
streamlit run app.py
```

## Design decisions
- **Separated logic from UI** so the engine can be tested and reused in notebooks or scripts.
- **IQR outlier rule** chosen over z-score because it is robust to skewed data.
- **Rule-based insights** keep the tool free, fast and private (no data leaves the machine).

## Roadmap
- [ ] LLM-generated narrative summary (optional API key)
- [ ] Target-column mode (feature importance, class balance)
- [ ] Automated cleaning suggestions with one-click apply
- [ ] Unit tests with pytest

## Author
Your Name · [LinkedIn](#) · [GitHub](#)
