# ──────────────────────────────────────────────────────────────────────────────
# app.py — Main Streamlit Dashboard for the CX Intelligence Platform
# ──────────────────────────────────────────────────────────────────────────────

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import os

from src.config import (
    DOMAIN_OPTIONS,
    CHART_COLORS,
    PLOTLY_LAYOUT_DEFAULTS,
    ANOMALY_THRESHOLD,
)
from src.preprocessing import (
    load_data,
    auto_suggest_columns,
    apply_column_mapping,
    preprocess_dataframe,
)
from src.sentiment import apply_vader, train_classifier, evaluate_vader_vs_ratings
from src.trends import (
    compute_monthly_sentiment,
    compute_mom_change,
    flag_anomalies,
    compute_category_breakdown,
    get_summary_stats,
)
from src.keywords import (
    extract_keywords_by_sentiment,
    extract_overall_keywords,
    generate_wordcloud_data,
)
from src.genai import generate_insights
from src.pdf_export import create_report


# ── Page Config ──────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="CX Intelligence Platform",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ───────────────────────────────────────────────────────────────

st.markdown("""
<style>
    /* ── Import fonts ── */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

    /* ── Global ── */
    .stApp {
        font-family: 'Inter', system-ui, -apple-system, sans-serif;
    }

    /* ── Hero header ── */
    .hero-header {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 50%, #0f172a 100%);
        border-radius: 16px;
        padding: 2rem 2.5rem;
        margin-bottom: 1.5rem;
        border: 1px solid rgba(99, 102, 241, 0.2);
        position: relative;
        overflow: hidden;
    }
    .hero-header::before {
        content: '';
        position: absolute;
        top: -50%;
        left: -50%;
        width: 200%;
        height: 200%;
        background: radial-gradient(circle, rgba(99, 102, 241, 0.08) 0%, transparent 50%);
        animation: pulse-glow 4s ease-in-out infinite;
    }
    @keyframes pulse-glow {
        0%, 100% { opacity: 0.5; transform: scale(1); }
        50% { opacity: 1; transform: scale(1.05); }
    }
    .hero-header h1 {
        color: #f1f5f9;
        font-size: 1.8rem;
        font-weight: 800;
        margin: 0;
        position: relative;
        letter-spacing: -0.02em;
    }
    .hero-header p {
        color: #94a3b8;
        font-size: 0.95rem;
        margin: 0.4rem 0 0 0;
        position: relative;
    }

    /* ── KPI metric cards ── */
    .kpi-card {
        background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
        border: 1px solid rgba(148, 163, 184, 0.1);
        border-radius: 14px;
        padding: 1.4rem 1.2rem;
        text-align: center;
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
        position: relative;
        overflow: hidden;
    }
    .kpi-card::after {
        content: '';
        position: absolute;
        top: 0; left: 0; right: 0;
        height: 3px;
        background: linear-gradient(90deg, #6366f1, #8b5cf6, #a78bfa);
        border-radius: 14px 14px 0 0;
    }
    .kpi-card:hover {
        transform: translateY(-3px);
        border-color: rgba(99, 102, 241, 0.3);
        box-shadow: 0 8px 25px rgba(99, 102, 241, 0.15);
    }
    .kpi-value {
        font-size: 2rem;
        font-weight: 800;
        color: #f1f5f9;
        margin: 0;
        letter-spacing: -0.03em;
    }
    .kpi-label {
        font-size: 0.78rem;
        color: #64748b;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        margin-top: 0.3rem;
        font-weight: 600;
    }
    .kpi-positive { color: #34d399 !important; }
    .kpi-negative { color: #f87171 !important; }
    .kpi-neutral  { color: #fbbf24 !important; }

    /* ── AI badge ── */
    .ai-badge {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        background: linear-gradient(135deg, rgba(99, 102, 241, 0.15), rgba(139, 92, 246, 0.15));
        border: 1px solid rgba(99, 102, 241, 0.3);
        border-radius: 20px;
        padding: 4px 14px;
        font-size: 0.75rem;
        font-weight: 600;
        color: #a5b4fc;
        letter-spacing: 0.03em;
    }

    /* ── Insight card ── */
    .insight-card {
        background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
        border: 1px solid rgba(148, 163, 184, 0.1);
        border-radius: 14px;
        padding: 1.5rem;
        margin: 1rem 0;
        line-height: 1.7;
        color: #cbd5e1;
        font-size: 0.95rem;
    }
    .insight-card h4 {
        color: #f1f5f9;
        font-weight: 700;
        margin-bottom: 0.7rem;
    }

    /* ── Anomaly badge ── */
    .anomaly-flag {
        display: inline-flex;
        align-items: center;
        gap: 4px;
        background: rgba(239, 68, 68, 0.12);
        color: #fca5a5;
        border: 1px solid rgba(239, 68, 68, 0.25);
        border-radius: 6px;
        padding: 2px 8px;
        font-size: 0.75rem;
        font-weight: 600;
    }

    /* ── Tab styling ── */
    .stTabs [data-baseweb="tab-list"] {
        gap: 4px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px 8px 0 0;
        padding: 8px 20px;
        font-weight: 600;
        font-size: 0.85rem;
    }

    /* ── Sidebar refinements ── */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f172a 0%, #1e293b 100%);
    }
    [data-testid="stSidebar"] .stMarkdown h3 {
        font-size: 0.85rem;
        text-transform: uppercase;
        letter-spacing: 0.1em;
        color: #64748b;
        font-weight: 700;
        margin-top: 1.2rem;
    }

    /* ── Hide default streamlit branding ── */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}

    /* ── Plotly chart container ── */
    .stPlotlyChart {
        border-radius: 12px;
        overflow: hidden;
    }
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════

with st.sidebar:
    st.markdown("### 🔑 API Configuration")
    hf_api_key = st.text_input(
        "Hugging Face API Token",
        type="password",
        help="Get a free token at huggingface.co/settings/tokens",
        placeholder="hf_...",
    )

    st.markdown("---")
    st.markdown("### 📁 Data Source")
    data_source = st.radio(
        "Choose data source:",
        ["Sample Dataset", "Upload Your Own"],
        index=0,
        label_visibility="collapsed",
    )

    df_raw = None

    if data_source == "Sample Dataset":
        sample_choice = st.selectbox(
            "Select sample dataset:",
            ["Product Reviews", "Movie Reviews"],
        )
        sample_map = {
            "Product Reviews": "data/sample_product_reviews.csv",
            "Movie Reviews": "data/sample_movie_reviews.csv",
        }
        sample_path = sample_map[sample_choice]
        if os.path.exists(sample_path):
            df_raw = load_data(sample_path, "csv")
        else:
            st.error(f"Sample file not found: {sample_path}")
    else:
        uploaded_file = st.file_uploader(
            "Upload CSV or Excel file",
            type=["csv", "xlsx", "xls"],
            help="Upload a file with at least a text column containing reviews.",
        )
        if uploaded_file is not None:
            file_type = "excel" if uploaded_file.name.endswith((".xlsx", ".xls")) else "csv"
            try:
                df_raw = load_data(uploaded_file, file_type)
            except Exception as e:
                st.error(f"Error reading file: {e}")

    # ── Column Mapping ───────────────────────────────────────────────────
    column_mapping = {}
    if df_raw is not None:
        st.markdown("---")
        st.markdown("### 🗂️ Column Mapping")
        suggestions = auto_suggest_columns(df_raw)
        columns_list = ["(none)"] + list(df_raw.columns)

        for logical_field, label in [
            ("review_text", "📝 Review Text *"),
            ("date", "📅 Date"),
            ("category", "📂 Category"),
            ("rating", "⭐ Rating"),
        ]:
            default_idx = 0
            if logical_field in suggestions:
                try:
                    default_idx = columns_list.index(suggestions[logical_field])
                except ValueError:
                    default_idx = 0
            selected = st.selectbox(
                label,
                columns_list,
                index=default_idx,
                key=f"map_{logical_field}",
            )
            column_mapping[logical_field] = selected if selected != "(none)" else None

        # Validate required
        if not column_mapping.get("review_text"):
            st.warning("⚠️ Please map the **Review Text** column.")

    # ── Domain Selector ─────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("### 🏷️ Domain")
    domain = st.selectbox("Select domain:", DOMAIN_OPTIONS, index=4)

    # ── Filters (populated after processing) ─────────────────────────────
    date_filter = None
    category_filter = None


# ══════════════════════════════════════════════════════════════════════════════
# HEADER
# ══════════════════════════════════════════════════════════════════════════════

st.markdown("""
<div class="hero-header">
    <h1>🔍 AI Customer Experience Intelligence</h1>
    <p>Sentiment analysis · Trend detection · GenAI insights · Domain-flexible</p>
</div>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# MAIN PROCESSING PIPELINE
# ══════════════════════════════════════════════════════════════════════════════

if df_raw is None or not column_mapping.get("review_text"):
    st.info(
        "👈 **Get started:** Select a sample dataset or upload your own file, "
        "then map the review text column in the sidebar."
    )
    st.stop()

# ── Apply mapping & preprocess ───────────────────────────────────────────────
try:
    df_mapped = apply_column_mapping(df_raw, column_mapping)
    df = preprocess_dataframe(df_mapped)
except Exception as e:
    st.error(f"❌ Preprocessing error: {e}")
    st.stop()

if len(df) == 0:
    st.error("No valid reviews remaining after preprocessing.")
    st.stop()

# ── Sentiment analysis ───────────────────────────────────────────────────────
df = apply_vader(df)

# ── Sidebar filters (now that we have processed data) ────────────────────────
with st.sidebar:
    st.markdown("---")
    st.markdown("### 🔎 Filters")
    if "date" in df.columns:
        date_min = df["date"].min().date()
        date_max = df["date"].max().date()
        date_filter = st.date_input(
            "Date range",
            value=(date_min, date_max),
            min_value=date_min,
            max_value=date_max,
        )
    if "category" in df.columns:
        all_categories = sorted(df["category"].dropna().unique().tolist())
        category_filter = st.multiselect(
            "Categories",
            all_categories,
            default=all_categories,
        )

# ── Apply filters ────────────────────────────────────────────────────────────
df_filtered = df.copy()
if date_filter and "date" in df_filtered.columns and len(date_filter) == 2:
    df_filtered = df_filtered[
        (df_filtered["date"].dt.date >= date_filter[0])
        & (df_filtered["date"].dt.date <= date_filter[1])
    ]
if category_filter and "category" in df_filtered.columns:
    df_filtered = df_filtered[df_filtered["category"].isin(category_filter)]

if len(df_filtered) == 0:
    st.warning("No reviews match the current filters. Adjust filters in the sidebar.")
    st.stop()

# ── Compute analytics ───────────────────────────────────────────────────────
stats = get_summary_stats(df_filtered)
monthly = compute_monthly_sentiment(df_filtered)
mom_change = compute_mom_change(monthly)
anomalies = flag_anomalies(mom_change)
cat_breakdown = compute_category_breakdown(df_filtered)
keywords = extract_keywords_by_sentiment(df_filtered)
overall_kw = extract_overall_keywords(df_filtered)
wc_data = generate_wordcloud_data(df_filtered)


# ══════════════════════════════════════════════════════════════════════════════
# DASHBOARD TABS
# ══════════════════════════════════════════════════════════════════════════════

tab_overview, tab_trends, tab_themes, tab_insights, tab_eval = st.tabs([
    "📊 Overview",
    "📈 Trends",
    "🔑 Themes",
    "🤖 AI Insights",
    "🧪 Evaluation",
])


# ── TAB 1: OVERVIEW ─────────────────────────────────────────────────────────

with tab_overview:
    # KPI cards
    cols = st.columns(4)
    with cols[0]:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-value">{stats['total_reviews']:,}</div>
            <div class="kpi-label">Total Reviews</div>
        </div>
        """, unsafe_allow_html=True)
    with cols[1]:
        pos_pct = stats.get('positive_pct', 0)
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-value kpi-positive">{pos_pct:.1f}%</div>
            <div class="kpi-label">Positive</div>
        </div>
        """, unsafe_allow_html=True)
    with cols[2]:
        neg_pct = stats.get('negative_pct', 0)
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-value kpi-negative">{neg_pct:.1f}%</div>
            <div class="kpi-label">Negative</div>
        </div>
        """, unsafe_allow_html=True)
    with cols[3]:
        avg_r = stats.get('avg_rating', 'N/A')
        avg_display = f"{avg_r}/5" if avg_r != 'N/A' else avg_r
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-value kpi-neutral">{avg_display}</div>
            <div class="kpi-label">Avg Rating</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Charts row
    col_pie, col_bar = st.columns(2)

    with col_pie:
        sent_counts = df_filtered["sentiment"].value_counts()
        fig_pie = go.Figure(data=[go.Pie(
            labels=sent_counts.index,
            values=sent_counts.values,
            marker=dict(colors=[CHART_COLORS.get(s, "#94a3b8") for s in sent_counts.index]),
            hole=0.45,
            textinfo="label+percent",
            textfont=dict(size=13),
            hovertemplate="<b>%{label}</b><br>Count: %{value}<br>Percentage: %{percent}<extra></extra>",
        )])
        fig_pie.update_layout(
            title=dict(text="Sentiment Distribution", font=dict(size=16, color="#f1f5f9")),
            showlegend=False,
            **PLOTLY_LAYOUT_DEFAULTS,
        )
        st.plotly_chart(fig_pie, use_container_width=True, key="pie_sentiment")

    with col_bar:
        if cat_breakdown is not None and not cat_breakdown.empty:
            fig_cat = go.Figure()
            for sentiment, color in CHART_COLORS.items():
                col_name = f"{sentiment}_pct"
                if col_name in cat_breakdown.columns:
                    fig_cat.add_trace(go.Bar(
                        name=sentiment.capitalize(),
                        x=cat_breakdown["category"],
                        y=cat_breakdown[col_name],
                        marker_color=color,
                        hovertemplate=f"<b>%{{x}}</b><br>{sentiment}: %{{y:.1f}}%<extra></extra>",
                    ))
            fig_cat.update_layout(
                barmode="stack",
                title=dict(text="Category Breakdown", font=dict(size=16, color="#f1f5f9")),
                xaxis_title="",
                yaxis_title="Percentage (%)",
                **PLOTLY_LAYOUT_DEFAULTS,
            )
            st.plotly_chart(fig_cat, use_container_width=True, key="bar_category")
        else:
            st.info("📂 No category column available for breakdown.")

    # Data preview
    with st.expander("📋 Data Preview", expanded=False):
        preview_cols = ["review_text", "sentiment", "sentiment_score"]
        if "date" in df_filtered.columns:
            preview_cols.insert(0, "date")
        if "category" in df_filtered.columns:
            preview_cols.insert(1, "category")
        if "rating" in df_filtered.columns:
            preview_cols.append("rating")
        available_cols = [c for c in preview_cols if c in df_filtered.columns]
        st.dataframe(
            df_filtered[available_cols].head(100),
            use_container_width=True,
            height=350,
        )


# ── TAB 2: TRENDS ───────────────────────────────────────────────────────────

with tab_trends:
    if monthly is not None and not monthly.empty:
        has_category = "category" in monthly.columns

        # Monthly sentiment trend line chart
        st.markdown("#### Monthly Sentiment Trends")

        if has_category:
            # Let user pick categories to view
            trend_categories = st.multiselect(
                "Filter trend by category:",
                sorted(monthly["category"].unique().tolist()),
                default=sorted(monthly["category"].unique().tolist())[:3],
                key="trend_cat_filter",
            )
            monthly_plot = monthly[monthly["category"].isin(trend_categories)]
        else:
            monthly_plot = monthly

        fig_trend = go.Figure()
        for sentiment, color in CHART_COLORS.items():
            col_name = f"{sentiment}_pct"
            if col_name not in monthly_plot.columns:
                continue
            if has_category:
                for cat in monthly_plot["category"].unique():
                    cat_data = monthly_plot[monthly_plot["category"] == cat]
                    fig_trend.add_trace(go.Scatter(
                        x=cat_data["month_str"],
                        y=cat_data[col_name],
                        mode="lines+markers",
                        name=f"{cat} - {sentiment}",
                        line=dict(color=color, width=2),
                        marker=dict(size=5),
                        opacity=0.8,
                        hovertemplate=f"<b>{cat}</b><br>Month: %{{x}}<br>{sentiment}: %{{y:.1f}}%<extra></extra>",
                    ))
            else:
                fig_trend.add_trace(go.Scatter(
                    x=monthly_plot["month_str"],
                    y=monthly_plot[col_name],
                    mode="lines+markers",
                    name=sentiment.capitalize(),
                    line=dict(color=color, width=2.5),
                    marker=dict(size=7),
                    hovertemplate=f"Month: %{{x}}<br>{sentiment}: %{{y:.1f}}%<extra></extra>",
                ))

        fig_trend.update_layout(
            title=dict(text="Sentiment Over Time", font=dict(size=16, color="#f1f5f9")),
            xaxis_title="Month",
            yaxis_title="Percentage (%)",
            hovermode="x unified",
            **PLOTLY_LAYOUT_DEFAULTS,
        )
        st.plotly_chart(fig_trend, use_container_width=True, key="line_trend")

        # Anomaly flags
        st.markdown("#### ⚠️ Anomaly Flags")
        st.caption(f"Flagged when month-over-month change exceeds ±{ANOMALY_THRESHOLD*100:.0f}%")
        if anomalies is not None and not anomalies.empty:
            display_cols = ["month_str"]
            if "category" in anomalies.columns:
                display_cols.append("category")
            display_cols.append("anomaly_reason")
            for col in ["positive_pct", "negative_pct", "total_reviews"]:
                if col in anomalies.columns:
                    display_cols.append(col)
            st.dataframe(
                anomalies[display_cols],
                use_container_width=True,
                height=250,
            )
        else:
            st.success("✅ No significant anomalies detected in the current data.")
    else:
        st.info("📅 No date column available — trend analysis requires a date field.")


# ── TAB 3: THEMES ───────────────────────────────────────────────────────────

with tab_themes:
    col_left, col_right = st.columns(2)

    with col_left:
        st.markdown("#### Top Keywords by Sentiment")
        if keywords:
            for sentiment in ["positive", "negative", "neutral"]:
                kw_list = keywords.get(sentiment, [])
                if kw_list:
                    words = [kw[0] for kw in kw_list[:12]]
                    scores = [kw[1] for kw in kw_list[:12]]
                    color = CHART_COLORS.get(sentiment, "#94a3b8")

                    fig_kw = go.Figure(go.Bar(
                        x=scores[::-1],
                        y=words[::-1],
                        orientation="h",
                        marker_color=color,
                        hovertemplate="<b>%{y}</b><br>TF-IDF score: %{x:.4f}<extra></extra>",
                    ))
                    fig_kw.update_layout(
                        title=dict(
                            text=f"{sentiment.capitalize()} Keywords",
                            font=dict(size=14, color="#f1f5f9"),
                        ),
                        height=320,
                        xaxis_title="TF-IDF Score",
                        **PLOTLY_LAYOUT_DEFAULTS,
                    )
                    st.plotly_chart(fig_kw, use_container_width=True, key=f"kw_{sentiment}")
        else:
            st.info("Not enough data to extract keywords.")

    with col_right:
        st.markdown("#### Word Cloud")
        if wc_data:
            # Create a scatter-based word cloud visualization
            words_sorted = sorted(wc_data.items(), key=lambda x: x[1], reverse=True)[:60]
            if words_sorted:
                max_freq = words_sorted[0][1]
                min_freq = words_sorted[-1][1] if len(words_sorted) > 1 else 1

                # Create pseudo-random positions for word cloud effect
                np.random.seed(42)
                n = len(words_sorted)
                x_pos = np.random.uniform(0, 10, n)
                y_pos = np.random.uniform(0, 10, n)
                sizes = [
                    max(10, int(60 * (freq / max_freq)))
                    for _, freq in words_sorted
                ]
                colors = [
                    f"hsl({int(200 + 160 * (freq / max_freq))}, 70%, 65%)"
                    for _, freq in words_sorted
                ]

                fig_wc = go.Figure(data=go.Scatter(
                    x=x_pos,
                    y=y_pos,
                    mode="text",
                    text=[w for w, _ in words_sorted],
                    textfont=dict(
                        size=sizes,
                        color=colors,
                        family="Inter, sans-serif",
                    ),
                    hovertemplate="<b>%{text}</b><extra></extra>",
                ))
                fig_wc.update_layout(
                    title=dict(text="Word Frequency Cloud", font=dict(size=16, color="#f1f5f9")),
                    xaxis=dict(visible=False),
                    yaxis=dict(visible=False),
                    height=600,
                    **PLOTLY_LAYOUT_DEFAULTS,
                )
                st.plotly_chart(fig_wc, use_container_width=True, key="wordcloud")
        else:
            st.info("Not enough data for word cloud.")


# ── TAB 4: AI INSIGHTS & RECOMMENDATIONS ────────────────────────────────────

with tab_insights:
    st.markdown('<span class="ai-badge">🤖 AI-Generated Content</span>', unsafe_allow_html=True)
    st.caption(
        "Summaries and recommendations are generated by an AI model based on "
        "**pre-computed statistics** — the model does not invent numbers."
    )

    # Check for API key
    if not hf_api_key:
        st.warning(
            "🔑 Enter your Hugging Face API token in the sidebar to enable AI-powered insights. "
            "A **template-based fallback** will be used if no token is provided."
        )

    col_summary, col_rec = st.columns(2)

    # Generate insights
    if "ai_insights" not in st.session_state or st.button(
        "🔄 Generate / Refresh Insights", type="primary"
    ):
        with st.spinner("Analyzing data and generating insights..."):
            insights = generate_insights(
                stats=stats,
                keywords=keywords,
                category_df=cat_breakdown,
                anomalies_df=anomalies,
                df=df_filtered,
                domain=domain,
                api_key=hf_api_key if hf_api_key else "",
            )
            st.session_state["ai_insights"] = insights

    insights = st.session_state.get("ai_insights", {})

    with col_summary:
        st.markdown("#### 📝 Summary")
        summary_text = insights.get("summary", "Click 'Generate' to create insights.")
        st.markdown(f'<div class="insight-card">{summary_text}</div>', unsafe_allow_html=True)

    with col_rec:
        st.markdown("#### 🎯 Recommendations")
        rec_text = insights.get("recommendations", "Click 'Generate' to create recommendations.")
        st.markdown(f'<div class="insight-card">{rec_text}</div>', unsafe_allow_html=True)

    if insights.get("error"):
        st.warning(f"⚠️ API issue (fallback used): {insights['error']}")

    # Prompt transparency
    with st.expander("🔍 View Prompts Sent to Model", expanded=False):
        if insights.get("summary_prompt"):
            st.markdown("**Summary Prompt:**")
            st.code(insights["summary_prompt"], language="text")
        if insights.get("recommendation_prompt"):
            st.markdown("**Recommendation Prompt:**")
            st.code(insights["recommendation_prompt"], language="text")

    # ── PDF Export ────────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("#### 📥 Export Report")

    if st.button("📄 Generate PDF Report", type="secondary"):
        with st.spinner("Building PDF report..."):
            # Prepare chart figures for PDF
            # Re-create with white background for print
            pdf_layout = dict(
                font=dict(family="Helvetica", size=11),
                paper_bgcolor="white",
                plot_bgcolor="white",
                margin=dict(l=40, r=40, t=50, b=40),
            )

            # Sentiment pie
            sent_counts_pdf = df_filtered["sentiment"].value_counts()
            fig_pie_pdf = go.Figure(data=[go.Pie(
                labels=sent_counts_pdf.index,
                values=sent_counts_pdf.values,
                marker=dict(colors=[CHART_COLORS.get(s, "#94a3b8") for s in sent_counts_pdf.index]),
                hole=0.4,
                textinfo="label+percent",
            )])
            fig_pie_pdf.update_layout(title="Sentiment Distribution", **pdf_layout)

            # Category breakdown
            fig_cat_pdf = None
            if cat_breakdown is not None and not cat_breakdown.empty:
                fig_cat_pdf = go.Figure()
                for sentiment, color in CHART_COLORS.items():
                    cn = f"{sentiment}_pct"
                    if cn in cat_breakdown.columns:
                        fig_cat_pdf.add_trace(go.Bar(
                            name=sentiment.capitalize(),
                            x=cat_breakdown["category"],
                            y=cat_breakdown[cn],
                            marker_color=color,
                        ))
                fig_cat_pdf.update_layout(barmode="stack", title="Category Breakdown", **pdf_layout)

            # Monthly trend
            fig_trend_pdf = None
            if monthly is not None and not monthly.empty:
                fig_trend_pdf = go.Figure()
                for sentiment, color in CHART_COLORS.items():
                    cn = f"{sentiment}_pct"
                    if cn in monthly.columns:
                        if "category" not in monthly.columns:
                            fig_trend_pdf.add_trace(go.Scatter(
                                x=monthly["month_str"],
                                y=monthly[cn],
                                mode="lines+markers",
                                name=sentiment.capitalize(),
                                line=dict(color=color),
                            ))
                fig_trend_pdf.update_layout(title="Monthly Sentiment Trends", **pdf_layout)

            # Keywords chart
            fig_kw_pdf = None
            if keywords:
                all_kw_data = []
                for sentiment in ["positive", "negative", "neutral"]:
                    for kw, score in keywords.get(sentiment, [])[:8]:
                        all_kw_data.append({"keyword": kw, "score": score, "sentiment": sentiment})
                if all_kw_data:
                    kw_df = pd.DataFrame(all_kw_data)
                    fig_kw_pdf = px.bar(
                        kw_df, x="score", y="keyword", color="sentiment",
                        orientation="h",
                        color_discrete_map=CHART_COLORS,
                        title="Top Keywords by Sentiment",
                    )
                    fig_kw_pdf.update_layout(**pdf_layout)

            try:
                pdf_bytes = create_report(
                    stats=stats,
                    charts={
                        "sentiment_dist": fig_pie_pdf,
                        "category_breakdown": fig_cat_pdf,
                        "monthly_trend": fig_trend_pdf,
                        "keywords_chart": fig_kw_pdf,
                    },
                    ai_summary=insights.get("summary", ""),
                    recommendations=insights.get("recommendations", ""),
                    domain=domain,
                    keywords=keywords,
                )
                st.download_button(
                    label="⬇️ Download PDF Report",
                    data=pdf_bytes,
                    file_name="cx_intelligence_report.pdf",
                    mime="application/pdf",
                )
                st.success("✅ PDF report generated successfully!")
            except Exception as e:
                st.error(f"❌ PDF generation failed: {e}")
                st.info("Tip: Ensure `kaleido` is installed for chart rendering: `pip install kaleido`")


# ── TAB 5: MODEL EVALUATION ─────────────────────────────────────────────────

with tab_eval:
    st.markdown("#### 🧪 Sentiment Model Evaluation")

    if "rating" not in df_filtered.columns:
        st.info(
            "⭐ **Rating column not available.** Model evaluation requires star ratings "
            "as ground truth. Upload a dataset with ratings to see evaluation metrics."
        )
    else:
        eval_col1, eval_col2 = st.columns(2)

        with eval_col1:
            st.markdown("##### VADER vs. Star Ratings")
            vader_eval = evaluate_vader_vs_ratings(df_filtered)
            if vader_eval:
                acc = vader_eval["accuracy"]
                acc_color = "kpi-positive" if acc > 0.7 else "kpi-neutral" if acc > 0.5 else "kpi-negative"
                st.markdown(f"""
                <div class="kpi-card">
                    <div class="kpi-value {acc_color}">{acc:.1%}</div>
                    <div class="kpi-label">VADER Agreement with Ratings</div>
                </div>
                """, unsafe_allow_html=True)
                st.caption(f"Evaluated on {vader_eval['sample_size']} reviews")

                # Confusion matrix heatmap
                cm = vader_eval["confusion_matrix"]
                labels = ["positive", "neutral", "negative"]
                fig_cm = go.Figure(data=go.Heatmap(
                    z=cm,
                    x=labels,
                    y=labels,
                    colorscale="Blues",
                    text=cm,
                    texttemplate="%{text}",
                    hovertemplate="True: %{y}<br>Predicted: %{x}<br>Count: %{z}<extra></extra>",
                ))
                fig_cm.update_layout(
                    title=dict(text="VADER Confusion Matrix", font=dict(size=14, color="#f1f5f9")),
                    xaxis_title="Predicted",
                    yaxis_title="Actual (from ratings)",
                    height=350,
                    **PLOTLY_LAYOUT_DEFAULTS,
                )
                st.plotly_chart(fig_cm, use_container_width=True, key="cm_vader")

                # Classification report
                with st.expander("📊 Detailed Classification Report"):
                    report = vader_eval["report"]
                    report_df = pd.DataFrame(report).T
                    st.dataframe(report_df.round(3), use_container_width=True)
            else:
                st.warning("Not enough data with ratings for evaluation.")

        with eval_col2:
            st.markdown("##### Trained Classifier (TF-IDF + LogReg)")
            with st.spinner("Training classifier..."):
                clf_result = train_classifier(df_filtered)
            if clf_result:
                clf_acc = clf_result["accuracy"]
                clf_color = "kpi-positive" if clf_acc > 0.7 else "kpi-neutral" if clf_acc > 0.5 else "kpi-negative"
                st.markdown(f"""
                <div class="kpi-card">
                    <div class="kpi-value {clf_color}">{clf_acc:.1%}</div>
                    <div class="kpi-label">Classifier Accuracy</div>
                </div>
                """, unsafe_allow_html=True)
                st.caption(f"Train: {clf_result['train_size']} | Test: {clf_result['test_size']}")

                # Confusion matrix
                cm2 = clf_result["confusion_matrix"]
                fig_cm2 = go.Figure(data=go.Heatmap(
                    z=cm2,
                    x=["positive", "neutral", "negative"],
                    y=["positive", "neutral", "negative"],
                    colorscale="Purples",
                    text=cm2,
                    texttemplate="%{text}",
                    hovertemplate="True: %{y}<br>Predicted: %{x}<br>Count: %{z}<extra></extra>",
                ))
                fig_cm2.update_layout(
                    title=dict(text="Classifier Confusion Matrix", font=dict(size=14, color="#f1f5f9")),
                    xaxis_title="Predicted",
                    yaxis_title="Actual",
                    height=350,
                    **PLOTLY_LAYOUT_DEFAULTS,
                )
                st.plotly_chart(fig_cm2, use_container_width=True, key="cm_clf")

                with st.expander("📊 Detailed Classification Report"):
                    report2 = clf_result["report"]
                    report_df2 = pd.DataFrame(report2).T
                    st.dataframe(report_df2.round(3), use_container_width=True)
            else:
                st.warning(
                    "Could not train classifier. Need ≥50 reviews with ratings "
                    "and at least 2 sentiment classes."
                )

        # Method comparison summary
        if vader_eval and clf_result:
            st.markdown("---")
            st.markdown("#### 📊 Method Comparison")
            comp_data = {
                "Method": ["VADER (Rule-based)", "TF-IDF + LogReg (Trained)"],
                "Accuracy": [f"{vader_eval['accuracy']:.1%}", f"{clf_result['accuracy']:.1%}"],
                "Type": ["No training needed", "Supervised (80/20 split)"],
                "Speed": ["Instant", "~1-3 seconds to train"],
            }
            st.dataframe(pd.DataFrame(comp_data), use_container_width=True, hide_index=True)


# ══════════════════════════════════════════════════════════════════════════════
# FOOTER
# ══════════════════════════════════════════════════════════════════════════════

st.markdown("---")
st.markdown(
    "<div style='text-align:center; color:#64748b; font-size:0.8rem; padding:1rem;'>"
    "AI Customer Experience Intelligence Platform · "
    "SIP Project — CSE-AIML · "
    "Built with Streamlit, scikit-learn, NLTK, Plotly & Hugging Face"
    "</div>",
    unsafe_allow_html=True,
)
