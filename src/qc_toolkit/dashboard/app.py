"""Streamlit dashboard for QC Toolkit."""
import sys
from pathlib import Path

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from src.qc_toolkit.data.adapters import get_adapter
from src.qc_toolkit.detectors import (
    IQROutlierDetector,
    MADOutlierDetector,
    MissingnessDetector,
    RollingZScoreDetector,
    StalePriceDetector,
    VarianceBreakDetector,
)
from src.qc_toolkit.imputation import ImpactEvaluator, get_imputer

# Page config
st.set_page_config(
    page_title="Market Data QC Toolkit",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS
st.markdown(
    """
<style>
    .metric-card {
        background-color: #f0f2f6;
        border-radius: 10px;
        padding: 15px;
        margin: 5px 0;
    }
    .flag-high { color: #ff4b4b; font-weight: bold; }
    .flag-medium { color: #ffa600; }
    .flag-low { color: #00cc96; }
</style>
""",
    unsafe_allow_html=True,
)


def main():
    st.title("📊 Market Data QC Toolkit")
    st.markdown("*Outliers • Variance Breaks • Stale Prices • Missingness*")

    # Sidebar controls
    with st.sidebar:
        st.header("⚙️ Configuration")

        # Ticker selection
        default_tickers = ["SPY", "QQQ", "AAPL", "TLT", "GLD"]
        tickers_input = st.text_input(
            "Tickers (comma-separated)",
            value=", ".join(default_tickers),
        )
        tickers = [t.strip().upper() for t in tickers_input.split(",") if t.strip()]

        # Date range
        col1, col2 = st.columns(2)
        with col1:
            start_date = st.date_input(
                "Start Date", value=pd.to_datetime("2022-01-01")
            )
        with col2:
            end_date = st.date_input("End Date", value=pd.to_datetime("2024-12-31"))

        st.divider()

        # Detection parameters
        st.subheader("Detection Parameters")

        mad_threshold = st.slider("MAD Threshold", 2.0, 5.0, 3.5, 0.5)
        iqr_multiplier = st.slider("IQR Multiplier", 1.0, 3.0, 1.5, 0.5)
        zscore_window = st.slider("Z-Score Window", 10, 50, 20, 5)
        zscore_threshold = st.slider("Z-Score Threshold", 2.0, 4.0, 3.0, 0.5)

        st.divider()

        # Imputation method
        st.subheader("Imputation")
        imputation_method = st.selectbox(
            "Method",
            ["ffill", "linear", "seasonal"],
            index=1,
        )

        st.divider()

        # Run button
        run_analysis = st.button(
            "🚀 Run Analysis", type="primary", use_container_width=True
        )

    # Main content
    if run_analysis and tickers:
        with st.spinner("Fetching data and running QC analysis..."):
            run_qc_analysis(
                tickers=tickers,
                start_date=str(start_date),
                end_date=str(end_date),
                mad_threshold=mad_threshold,
                iqr_multiplier=iqr_multiplier,
                zscore_window=zscore_window,
                zscore_threshold=zscore_threshold,
                imputation_method=imputation_method,
            )
    else:
        # Show instructions
        st.info(
            "👈 Configure parameters in the sidebar and click **Run Analysis** to start."
        )

        # Show sample output
        st.subheader("What This Tool Does")
        col1, col2 = st.columns(2)

        with col1:
            st.markdown(
                """
            **Quality Control Checks:**
            - 🔴 **Outlier Detection**: MAD, IQR, Rolling Z-Score
            - 🟠 **Stale Price Detection**: Consecutive unchanged values
            - 🟡 **Variance Breaks**: Volatility regime changes
            - 🔵 **Missingness Profiling**: Gaps and patterns
            """
            )

        with col2:
            st.markdown(
                """
            **Imputation & Evaluation:**
            - Forward-fill, Linear, Seasonal methods
            - Before/After volatility comparison
            - VaR impact analysis
            - Exportable CSV/JSON reports
            """
            )


def run_qc_analysis(
    tickers: list[str],
    start_date: str,
    end_date: str,
    mad_threshold: float,
    iqr_multiplier: float,
    zscore_window: int,
    zscore_threshold: float,
    imputation_method: str,
):
    """Run QC analysis and display results."""

    # Fetch data
    adapter = get_adapter("yfinance")
    data = adapter.fetch_multiple(tickers, start_date, end_date, show_progress=False)

    if not data:
        st.error("No data fetched. Check tickers and date range.")
        return

    # Store results in session state
    all_results = {}

    # Initialize detectors
    detectors = {
        "MAD": MADOutlierDetector(threshold=mad_threshold),
        "IQR": IQROutlierDetector(multiplier=iqr_multiplier),
        "Z-Score": RollingZScoreDetector(
            window=zscore_window, threshold=zscore_threshold
        ),
        "Stale": StalePriceDetector(),
        "Variance": VarianceBreakDetector(),
        "Missingness": MissingnessDetector(),
    }

    # Run analysis for each ticker
    for ticker, df in data.items():
        results = {}
        close = df["Close"]

        for name, detector in detectors.items():
            results[name] = detector.detect(close)

        # Imputation
        imputer = get_imputer(imputation_method)
        imputation_result = imputer.impute(close)

        evaluator = ImpactEvaluator()
        impact = evaluator.evaluate(close, imputation_result.imputed)

        all_results[ticker] = {
            "data": df,
            "detections": results,
            "imputation": imputation_result,
            "impact": impact,
        }

    # Display results
    st.success(f"✅ Analysis complete for {len(all_results)} instruments")

    # Summary metrics
    st.subheader("📋 Summary")
    display_summary_table(all_results)

    # Detailed view per ticker
    st.subheader("🔍 Detailed Analysis")
    selected_ticker = st.selectbox("Select Instrument", list(all_results.keys()))

    if selected_ticker:
        display_ticker_analysis(selected_ticker, all_results[selected_ticker])


def display_summary_table(all_results: dict):
    """Display summary table across all tickers."""
    rows = []
    for ticker, results in all_results.items():
        row = {"Ticker": ticker}

        # Detection counts
        for name, detection in results["detections"].items():
            row[f"{name} Flags"] = detection.flagged_count
            row[f"{name} %"] = f"{detection.flagged_pct:.1f}%"

        # Volatility impact
        impact = results["impact"]
        row["Vol Before"] = f"{impact.volatility_before:.2%}"
        row["Vol After"] = f"{impact.volatility_after:.2%}"
        row["Vol Δ"] = f"{impact.volatility_change_pct:+.1f}%"

        rows.append(row)

    df = pd.DataFrame(rows)
    st.dataframe(df, use_container_width=True, hide_index=True)


def display_ticker_analysis(ticker: str, results: dict):
    """Display detailed analysis for a single ticker."""
    data = results["data"]
    detections = results["detections"]
    imputation = results["imputation"]
    impact = results["impact"]

    # Create tabs
    tab1, tab2, tab3, tab4 = st.tabs(
        ["📈 Price & Flags", "🔬 Detection Details", "🔧 Imputation Impact", "📊 Missingness"]
    )

    with tab1:
        display_price_chart(ticker, data, detections)

    with tab2:
        display_detection_details(detections)

    with tab3:
        display_imputation_impact(ticker, data, imputation, impact)

    with tab4:
        display_missingness_analysis(detections.get("Missingness"))


def display_price_chart(ticker: str, data: pd.DataFrame, detections: dict):
    """Display price chart with detection flags overlaid."""
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.05,
        row_heights=[0.7, 0.3],
        subplot_titles=(f"{ticker} Price with QC Flags", "Flag Counts by Date"),
    )

    # Price line
    fig.add_trace(
        go.Scatter(
            x=data.index,
            y=data["Close"],
            mode="lines",
            name="Close Price",
            line=dict(color="#1f77b4", width=1),
        ),
        row=1,
        col=1,
    )

    # Add flag markers
    colors = {
        "MAD": "#ff4b4b",
        "IQR": "#ffa600",
        "Z-Score": "#00cc96",
        "Stale": "#ab63fa",
        "Variance": "#19d3f3",
    }

    for name, detection in detections.items():
        if name == "Missingness":
            continue

        flagged_idx = detection.flags[detection.flags].index
        if len(flagged_idx) > 0:
            fig.add_trace(
                go.Scatter(
                    x=flagged_idx,
                    y=data.loc[flagged_idx, "Close"],
                    mode="markers",
                    name=f"{name} Flag",
                    marker=dict(
                        color=colors.get(name, "#636363"),
                        size=8,
                        symbol="circle",
                    ),
                ),
                row=1,
                col=1,
            )

    # Flag counts over time (rolling)
    flag_df = pd.DataFrame(index=data.index)
    for name, detection in detections.items():
        if name != "Missingness":
            flag_df[name] = (
                detection.flags.reindex(data.index, fill_value=False).astype(int)
            )

    flag_df["Total"] = flag_df.sum(axis=1)
    rolling_flags = flag_df["Total"].rolling(20).sum()

    fig.add_trace(
        go.Bar(
            x=data.index,
            y=rolling_flags,
            name="Rolling Flag Count (20d)",
            marker_color="#636363",
        ),
        row=2,
        col=1,
    )

    fig.update_layout(
        height=600,
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    fig.update_xaxes(title_text="Date", row=2, col=1)
    fig.update_yaxes(title_text="Price", row=1, col=1)
    fig.update_yaxes(title_text="Flags", row=2, col=1)

    st.plotly_chart(fig, use_container_width=True)


def display_detection_details(detections: dict):
    """Display detailed detection statistics."""
    cols = st.columns(3)

    for i, (name, detection) in enumerate(detections.items()):
        if name == "Missingness":
            continue

        with cols[i % 3]:
            # Color based on severity
            pct = detection.flagged_pct
            if pct > 5:
                color = "🔴"
            elif pct > 2:
                color = "🟠"
            else:
                color = "🟢"

            st.metric(
                label=f"{color} {name}",
                value=f"{detection.flagged_count} flags",
                delta=f"{pct:.2f}%",
            )

            # Show sample flagged dates
            flagged = detection.flagged_dates()
            if len(flagged) > 0:
                with st.expander(f"View flagged dates ({len(flagged)})"):
                    st.write(flagged[:20].strftime("%Y-%m-%d").tolist())
                    if len(flagged) > 20:
                        st.caption(f"... and {len(flagged) - 20} more")


def display_imputation_impact(ticker: str, data: pd.DataFrame, imputation, impact):
    """Display before/after imputation comparison."""
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**Before/After Metrics**")

        metrics_df = pd.DataFrame(
            {
                "Metric": [
                    "Volatility (Ann.)",
                    "Max Drawdown",
                    "VaR (95%)",
                    "NaN Count",
                ],
                "Before": [
                    f"{impact.volatility_before:.2%}",
                    f"{impact.max_drawdown_before:.2%}",
                    f"{impact.var_95_before:.4f}",
                    str(impact.nans_before),
                ],
                "After": [
                    f"{impact.volatility_after:.2%}",
                    f"{impact.max_drawdown_after:.2%}",
                    f"{impact.var_95_after:.4f}",
                    str(impact.nans_after),
                ],
                "Change": [
                    f"{impact.volatility_change_pct:+.1f}%",
                    f"{(impact.max_drawdown_after - impact.max_drawdown_before):.2%}",
                    f"{(impact.var_95_after - impact.var_95_before):.4f}",
                    f"{impact.nans_after - impact.nans_before}",
                ],
            }
        )
        st.dataframe(metrics_df, hide_index=True, use_container_width=True)

    with col2:
        st.markdown("**Volatility Comparison**")

        # Returns distribution comparison
        returns_before = data["Close"].pct_change().dropna()
        returns_after = imputation.imputed.pct_change().dropna()

        fig = go.Figure()
        fig.add_trace(
            go.Histogram(
                x=returns_before,
                name="Before",
                opacity=0.7,
                nbinsx=50,
            )
        )
        fig.add_trace(
            go.Histogram(
                x=returns_after,
                name="After",
                opacity=0.7,
                nbinsx=50,
            )
        )
        fig.update_layout(
            barmode="overlay",
            title="Returns Distribution",
            xaxis_title="Daily Return",
            yaxis_title="Frequency",
            height=300,
        )
        st.plotly_chart(fig, use_container_width=True)


def display_missingness_analysis(missingness_result):
    """Display missingness analysis."""
    if missingness_result is None:
        st.info("No missingness analysis available.")
        return

    profile = missingness_result.metadata.get("profile")
    if profile is None:
        st.info("No missingness profile available.")
        return

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Missing Days", profile.total_missing)
        st.metric("Missing %", f"{profile.missing_pct:.2f}%")
        st.metric("Longest Streak", f"{profile.longest_streak} days")

    with col2:
        if profile.weekday_distribution:
            # Weekday heatmap
            weekdays = list(profile.weekday_distribution.keys())
            values = list(profile.weekday_distribution.values())

            fig = px.bar(
                x=weekdays,
                y=values,
                title="Missing Data by Weekday",
                labels={"x": "Day", "y": "% of Missing"},
            )
            fig.update_layout(height=300)
            st.plotly_chart(fig, use_container_width=True)

    # Missing streaks
    if profile.missing_streaks:
        st.markdown("**Longest Missing Streaks**")
        streaks_df = pd.DataFrame(profile.missing_streaks[:10])
        streaks_df["start"] = pd.to_datetime(streaks_df["start"]).dt.strftime(
            "%Y-%m-%d"
        )
        streaks_df["end"] = pd.to_datetime(streaks_df["end"]).dt.strftime("%Y-%m-%d")
        st.dataframe(streaks_df, hide_index=True)


if __name__ == "__main__":
    main()
