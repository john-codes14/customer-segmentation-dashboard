"""
Customer Segmentation & Customer Analytics Dashboard
======================================================
Interactive Streamlit dashboard for customer segmentation analysis.
Features KPI cards, interactive visualizations, business insights,
searchable data table, and export functionality.

Run with: streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import io
import base64
from datetime import datetime

# Import project modules
from preprocessing import preprocess_data, get_preprocessing_report
from clustering import (apply_kmeans, find_optimal_clusters, 
                        get_segment_statistics, get_clustering_summary)

# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Customer Segmentation & Customer Analytics Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────────────────────────────────────
# CUSTOM CSS FOR PROFESSIONAL UI
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* Main container */
    .main > div {
        padding: 1rem 2rem;
    }

    /* Dashboard title */
    .dashboard-title {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1a1a2e;
        text-align: center;
        margin-bottom: 0.5rem;
        letter-spacing: -0.5px;
    }

    .dashboard-subtitle {
        font-size: 1rem;
        color: #6c757d;
        text-align: center;
        margin-bottom: 2rem;
    }

    /* KPI Cards */
    .kpi-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-radius: 16px;
        padding: 1.5rem;
        text-align: center;
        box-shadow: 0 8px 32px rgba(102, 126, 234, 0.3);
        transition: transform 0.3s ease;
    }

    .kpi-card:hover {
        transform: translateY(-5px);
    }

    .kpi-value {
        font-size: 2.2rem;
        font-weight: 800;
        color: white;
        margin: 0;
    }

    .kpi-label {
        font-size: 0.9rem;
        color: rgba(255,255,255,0.85);
        margin-top: 0.3rem;
        text-transform: uppercase;
        letter-spacing: 1px;
    }

    .kpi-card-alt1 {
        background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
        box-shadow: 0 8px 32px rgba(245, 87, 108, 0.3);
    }

    .kpi-card-alt2 {
        background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%);
        box-shadow: 0 8px 32px rgba(79, 172, 254, 0.3);
    }

    .kpi-card-alt3 {
        background: linear-gradient(135deg, #43e97b 0%, #38f9d7 100%);
        box-shadow: 0 8px 32px rgba(67, 233, 123, 0.3);
    }

    /* Section headers */
    .section-header {
        font-size: 1.4rem;
        font-weight: 700;
        color: #1a1a2e;
        margin: 2rem 0 1rem 0;
        padding-bottom: 0.5rem;
        border-bottom: 3px solid #667eea;
        display: inline-block;
    }

    /* Insight cards */
    .insight-card {
        background: white;
        border-radius: 12px;
        padding: 1.2rem;
        border-left: 4px solid #667eea;
        box-shadow: 0 4px 15px rgba(0,0,0,0.08);
        margin-bottom: 1rem;
        transition: all 0.3s ease;
    }

    .insight-card:hover {
        box-shadow: 0 8px 25px rgba(0,0,0,0.12);
        transform: translateX(5px);
    }

    .insight-title {
        font-size: 0.85rem;
        font-weight: 600;
        color: #6c757d;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        margin-bottom: 0.3rem;
    }

    .insight-value {
        font-size: 1.3rem;
        font-weight: 700;
        color: #1a1a2e;
    }

    .insight-desc {
        font-size: 0.85rem;
        color: #6c757d;
        margin-top: 0.3rem;
    }

    /* Sidebar styling */
    .css-1d391kg {
        background-color: #f8f9fa;
    }

    /* Data table styling */
    .stDataFrame {
        border-radius: 12px;
        overflow: hidden;
    }

    /* Export buttons */
    .stDownloadButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.6rem 1.5rem;
        font-weight: 600;
        transition: all 0.3s ease;
    }

    .stDownloadButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(102, 126, 234, 0.4);
    }

    /* Metric cards in sidebar */
    .sidebar-metric {
        background: white;
        border-radius: 10px;
        padding: 1rem;
        margin: 0.5rem 0;
        box-shadow: 0 2px 8px rgba(0,0,0,0.05);
    }

    /* Footer */
    .footer {
        text-align: center;
        color: #adb5bd;
        font-size: 0.8rem;
        margin-top: 3rem;
        padding: 1rem;
        border-top: 1px solid #e9ecef;
    }

    /* Custom scrollbar */
    ::-webkit-scrollbar {
        width: 8px;
    }

    ::-webkit-scrollbar-track {
        background: #f1f1f1;
    }

    ::-webkit-scrollbar-thumb {
        background: #667eea;
        border-radius: 4px;
    }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# DATA LOADING & PROCESSING (Cached)
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_data
def load_and_process_data():
    """Load, preprocess, and segment customer data."""
    df, df_scaled, prep_summary = preprocess_data("customer_data.csv")
    features = ['Age', 'AnnualIncome', 'SpendingScore', 'TotalSpent', 'PurchaseCount']

    # Find optimal clusters (for elbow chart)
    elbow_results = find_optimal_clusters(df_scaled, features)

    # Apply K-Means clustering
    df_segmented, kmeans_model, cluster_stats = apply_kmeans(df, df_scaled, features, n_clusters=5)

    # Get statistics
    segment_stats = get_segment_statistics(df_segmented)
    clustering_summary = get_clustering_summary(df_segmented, kmeans_model, features)

    return df_segmented, df_scaled, prep_summary, elbow_results, segment_stats, clustering_summary

# Load data
df, df_scaled, prep_summary, elbow_results, segment_stats, clustering_summary = load_and_process_data()

# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR FILTERS
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🔍 Filters & Controls")
    st.markdown("---")

    # Segment filter
    segment_options = ['All'] + sorted(df['Segment'].unique().tolist())
    selected_segment = st.selectbox("📦 Customer Segment", segment_options)

    # Region filter
    region_options = ['All'] + sorted(df['Region'].unique().tolist())
    selected_region = st.selectbox("🌍 Region", region_options)

    # Gender filter
    gender_options = ['All'] + sorted(df['Gender'].unique().tolist())
    selected_gender = st.selectbox("⚧ Gender", gender_options)

    # Age range filter
    min_age, max_age = int(df['Age'].min()), int(df['Age'].max())
    age_range = st.slider("🎂 Age Range", min_age, max_age, (min_age, max_age))

    st.markdown("---")

    # Quick stats in sidebar
    st.markdown("### 📊 Quick Stats")
    st.markdown(f"""
    <div class="sidebar-metric">
        <div style="font-size:0.8rem; color:#6c757d;">Total Records</div>
        <div style="font-size:1.4rem; font-weight:700; color:#1a1a2e;">{len(df):,}</div>
    </div>
    <div class="sidebar-metric">
        <div style="font-size:0.8rem; color:#6c757d;">Avg. Spending</div>
        <div style="font-size:1.4rem; font-weight:700; color:#1a1a2e;">${df['TotalSpent'].mean():,.0f}</div>
    </div>
    <div class="sidebar-metric">
        <div style="font-size:0.8rem; color:#6c757d;">Avg. Income</div>
        <div style="font-size:1.4rem; font-weight:700; color:#1a1a2e;">${df['AnnualIncome'].mean():,.0f}</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### 📁 Export Data")

    # Apply filters
    filtered_df = df.copy()
    if selected_segment != 'All':
        filtered_df = filtered_df[filtered_df['Segment'] == selected_segment]
    if selected_region != 'All':
        filtered_df = filtered_df[filtered_df['Region'] == selected_region]
    if selected_gender != 'All':
        filtered_df = filtered_df[filtered_df['Gender'] == selected_gender]
    filtered_df = filtered_df[(filtered_df['Age'] >= age_range[0]) & (filtered_df['Age'] <= age_range[1])]

    # CSV Export
    csv = filtered_df.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="📥 Download CSV",
        data=csv,
        file_name=f"customer_segmentation_{datetime.now().strftime('%Y%m%d')}.csv",
        mime="text/csv",
        use_container_width=True
    )

    # Excel Export
    try:
        import openpyxl
        buffer = io.BytesIO()
        with pd.ExcelWriter(buffer, engine='openpyxl') as writer:
            filtered_df.to_excel(writer, sheet_name='Customer Data', index=False)
            segment_stats.to_excel(writer, sheet_name='Segment Statistics', index=False)

        st.download_button(
            label="📥 Download Excel",
            data=buffer.getvalue(),
            file_name=f"customer_segmentation_{datetime.now().strftime('%Y%m%d')}.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True
        )
    except ImportError:
        st.info("Install openpyxl for Excel export: `pip install openpyxl`")

# ─────────────────────────────────────────────────────────────────────────────
# MAIN DASHBOARD
# ─────────────────────────────────────────────────────────────────────────────
st.markdown('<div class="dashboard-title">📊 Customer Segmentation & Customer Analytics Dashboard</div>', 
              unsafe_allow_html=True)
st.markdown('<div class="dashboard-subtitle">Machine Learning-Powered Customer Insights | K-Means Clustering Analysis</div>', 
              unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# KPI CARDS
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("---")
col1, col2, col3, col4 = st.columns(4)

with col1:
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-value">{len(filtered_df):,}</div>
        <div class="kpi-label">Total Customers</div>
    </div>
    """, unsafe_allow_html=True)

with col2:
    avg_spending = filtered_df['TotalSpent'].mean()
    st.markdown(f"""
    <div class="kpi-card kpi-card-alt1">
        <div class="kpi-value">${avg_spending:,.0f}</div>
        <div class="kpi-label">Average Spending</div>
    </div>
    """, unsafe_allow_html=True)

with col3:
    n_segments = filtered_df['Segment'].nunique()
    st.markdown(f"""
    <div class="kpi-card kpi-card-alt2">
        <div class="kpi-value">{n_segments}</div>
        <div class="kpi-label">Active Segments</div>
    </div>
    """, unsafe_allow_html=True)

with col4:
    highest_value = clustering_summary['highest_value_segment']
    st.markdown(f"""
    <div class="kpi-card kpi-card-alt3">
        <div class="kpi-value" style="font-size:1.1rem;">{highest_value}</div>
        <div class="kpi-label">Highest Value Segment</div>
    </div>
    """, unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# VISUALIZATIONS
# ─────────────────────────────────────────────────────────────────────────────
st.markdown('<div class="section-header">📈 Interactive Visualizations</div>', unsafe_allow_html=True)

# Row 1: Segment Distribution & Customer Count by Region
col1, col2 = st.columns(2)

with col1:
    st.markdown("#### 📦 Segment Distribution")
    segment_counts = filtered_df['Segment'].value_counts().reset_index()
    segment_counts.columns = ['Segment', 'Count']

    colors = ['#667eea', '#f5576c', '#4facfe', '#43e97b', '#fa709a']
    fig1 = px.bar(segment_counts, x='Segment', y='Count', 
                  color='Segment', color_discrete_sequence=colors,
                  text='Count', template='plotly_white')
    fig1.update_traces(textposition='outside', textfont_size=12)
    fig1.update_layout(showlegend=False, height=400, 
                       xaxis_title="", yaxis_title="Customer Count",
                       font=dict(family="Arial", size=12))
    st.plotly_chart(fig1, use_container_width=True)

with col2:
    st.markdown("#### 🌍 Customer Count by Region")
    region_counts = filtered_df['Region'].value_counts().reset_index()
    region_counts.columns = ['Region', 'Count']

    fig2 = px.bar(region_counts, x='Region', y='Count',
                  color='Region', color_discrete_sequence=['#667eea', '#f5576c', '#4facfe', '#43e97b'],
                  text='Count', template='plotly_white')
    fig2.update_traces(textposition='outside', textfont_size=12)
    fig2.update_layout(showlegend=False, height=400,
                       xaxis_title="", yaxis_title="Customer Count",
                       font=dict(family="Arial", size=12))
    st.plotly_chart(fig2, use_container_width=True)

# Row 2: Spending by Segment & Gender Distribution
col1, col2 = st.columns(2)

with col1:
    st.markdown("#### 💰 Average Spending by Segment")
    spending_by_segment = filtered_df.groupby('Segment')['TotalSpent'].mean().reset_index()
    spending_by_segment = spending_by_segment.sort_values('TotalSpent', ascending=True)

    fig3 = px.bar(spending_by_segment, x='TotalSpent', y='Segment', 
                  orientation='h', color='TotalSpent',
                  color_continuous_scale=['#667eea', '#764ba2'],
                  text=spending_by_segment['TotalSpent'].apply(lambda x: f'${x:,.0f}'),
                  template='plotly_white')
    fig3.update_traces(textposition='outside', textfont_size=11)
    fig3.update_layout(showlegend=False, height=400,
                       xaxis_title="Average Spending ($)", yaxis_title="",
                       font=dict(family="Arial", size=12),
                       coloraxis_showscale=False)
    st.plotly_chart(fig3, use_container_width=True)

with col2:
    st.markdown("#### ⚧ Gender Distribution")
    gender_counts = filtered_df['Gender'].value_counts().reset_index()
    gender_counts.columns = ['Gender', 'Count']

    fig4 = px.pie(gender_counts, values='Count', names='Gender', 
                  hole=0.55, color='Gender',
                  color_discrete_map={'Male': '#667eea', 'Female': '#f5576c'},
                  template='plotly_white')
    fig4.update_traces(textinfo='percent+label', textfont_size=13,
                       pull=[0.02, 0.02])
    fig4.update_layout(height=400, showlegend=True,
                       legend=dict(orientation="h", yanchor="bottom", y=-0.1, xanchor="center", x=0.5),
                       font=dict(family="Arial", size=12))
    st.plotly_chart(fig4, use_container_width=True)

# Row 3: Income vs Spending Scatter & Age Distribution
col1, col2 = st.columns(2)

with col1:
    st.markdown("#### 💳 Income vs Spending (by Segment)")

    segment_colors = {
        'Premium Customers': '#f5576c',
        'Loyal Customers': '#667eea',
        'High Potential Customers': '#43e97b',
        'Regular Customers': '#4facfe',
        'Budget Customers': '#fa709a'
    }

    fig5 = px.scatter(filtered_df, x='AnnualIncome', y='TotalSpent',
                      color='Segment', size='PurchaseCount',
                      hover_data=['CustomerID', 'Age', 'Gender', 'Region'],
                      color_discrete_map=segment_colors,
                      template='plotly_white', opacity=0.7)
    fig5.update_layout(height=450,
                       xaxis_title="Annual Income ($)", 
                       yaxis_title="Total Spent ($)",
                       font=dict(family="Arial", size=12),
                       legend=dict(orientation="h", yanchor="bottom", y=-0.25, 
                                  xanchor="center", x=0.5))
    st.plotly_chart(fig5, use_container_width=True)

with col2:
    st.markdown("#### 🎂 Age Distribution")
    fig6 = px.histogram(filtered_df, x='Age', nbins=20, 
                        color='Segment', color_discrete_sequence=list(segment_colors.values()),
                        template='plotly_white', marginal='box')
    fig6.update_layout(height=450,
                       xaxis_title="Age", yaxis_title="Count",
                       font=dict(family="Arial", size=12),
                       legend=dict(orientation="h", yanchor="bottom", y=-0.25,
                                  xanchor="center", x=0.5))
    st.plotly_chart(fig6, use_container_width=True)

# ─────────────────────────────────────────────────────────────────────────────
# ELBOW METHOD CHART
# ─────────────────────────────────────────────────────────────────────────────
st.markdown('<div class="section-header">🎯 Elbow Method - Optimal Cluster Analysis</div>', unsafe_allow_html=True)

fig_elbow = make_subplots(rows=1, cols=2, 
                          subplot_titles=('Elbow Method (Inertia)', 'Silhouette Score Analysis'),
                          horizontal_spacing=0.12)

# Inertia plot
fig_elbow.add_trace(
    go.Scatter(x=elbow_results['cluster_range'], y=elbow_results['inertia'],
               mode='lines+markers', name='Inertia',
               line=dict(color='#667eea', width=3),
               marker=dict(size=10, color='#667eea')),
    row=1, col=1
)
fig_elbow.add_vline(x=5, line_dash="dash", line_color="#f5576c", line_width=2, row=1, col=1)
fig_elbow.add_annotation(x=5, y=max(elbow_results['inertia'])*0.5, 
                         text="Optimal K=5", showarrow=True, 
                         arrowhead=2, arrowcolor="#f5576c",
                         font=dict(color="#f5576c", size=14), row=1, col=1)

# Silhouette plot
fig_elbow.add_trace(
    go.Scatter(x=elbow_results['cluster_range'], y=elbow_results['silhouette'],
               mode='lines+markers', name='Silhouette Score',
               line=dict(color='#43e97b', width=3),
               marker=dict(size=10, color='#43e97b')),
    row=1, col=2
)
fig_elbow.add_vline(x=5, line_dash="dash", line_color="#f5576c", line_width=2, row=1, col=2)

fig_elbow.update_layout(height=400, template='plotly_white', showlegend=False,
                        font=dict(family="Arial", size=12))
fig_elbow.update_xaxes(title_text="Number of Clusters (K)", row=1, col=1)
fig_elbow.update_xaxes(title_text="Number of Clusters (K)", row=1, col=2)
fig_elbow.update_yaxes(title_text="Inertia (WCSS)", row=1, col=1)
fig_elbow.update_yaxes(title_text="Silhouette Score", row=1, col=2)

st.plotly_chart(fig_elbow, use_container_width=True)

# ─────────────────────────────────────────────────────────────────────────────
# BUSINESS INSIGHTS SECTION
# ─────────────────────────────────────────────────────────────────────────────
st.markdown('<div class="section-header">💡 Business Insights & Recommendations</div>', unsafe_allow_html=True)

# Calculate insights from filtered data
largest_segment = filtered_df['Segment'].value_counts().idxmax()
largest_count = filtered_df['Segment'].value_counts().max()

highest_spending = filtered_df.groupby('Segment')['TotalSpent'].mean().idxmax()
highest_spending_avg = filtered_df.groupby('Segment')['TotalSpent'].mean().max()

lowest_spending = filtered_df.groupby('Segment')['TotalSpent'].mean().idxmin()
lowest_spending_avg = filtered_df.groupby('Segment')['TotalSpent'].mean().min()

top_region = filtered_df['Region'].value_counts().idxmax()
top_region_count = filtered_df['Region'].value_counts().max()

# Marketing strategies by segment
marketing_strategies = {
    'Premium Customers': 'VIP loyalty programs, exclusive product launches, personalized concierge services, and premium tier rewards.',
    'Loyal Customers': 'Referral incentives, subscription models, cross-selling complementary products, and community engagement programs.',
    'High Potential Customers': 'Targeted upselling campaigns, personalized recommendations, limited-time offers, and credit/financing options.',
    'Regular Customers': 'Frequency-based rewards, seasonal promotions, email marketing campaigns, and bundle deals.',
    'Budget Customers': 'Value-oriented promotions, discount alerts, clearance sales, and entry-level product recommendations.'
}

# Determine recommended strategy based on largest segment
recommended_strategy = marketing_strategies.get(largest_segment, 'General retention and engagement campaigns.')

insight_col1, insight_col2, insight_col3 = st.columns(3)

with insight_col1:
    st.markdown(f"""
    <div class="insight-card">
        <div class="insight-title">🏆 Largest Customer Segment</div>
        <div class="insight-value">{largest_segment}</div>
        <div class="insight-desc">{largest_count:,} customers ({largest_count/len(filtered_df)*100:.1f}% of total)</div>
    </div>
    <div class="insight-card">
        <div class="insight-title">📈 Highest Spending Segment</div>
        <div class="insight-value">{highest_spending}</div>
        <div class="insight-desc">Avg. spending: ${highest_spending_avg:,.0f} per customer</div>
    </div>
    """, unsafe_allow_html=True)

with insight_col2:
    st.markdown(f"""
    <div class="insight-card">
        <div class="insight-title">📉 Lowest Spending Segment</div>
        <div class="insight-value">{lowest_spending}</div>
        <div class="insight-desc">Avg. spending: ${lowest_spending_avg:,.0f} per customer</div>
    </div>
    <div class="insight-card">
        <div class="insight-title">🌍 Top Region</div>
        <div class="insight-value">{top_region}</div>
        <div class="insight-desc">{top_region_count:,} customers ({top_region_count/len(filtered_df)*100:.1f}% of total)</div>
    </div>
    """, unsafe_allow_html=True)

with insight_col3:
    st.markdown(f"""
    <div class="insight-card">
        <div class="insight-title">🎯 Recommended Strategy</div>
        <div class="insight-value" style="font-size:1rem;">{largest_segment}</div>
        <div class="insight-desc">{recommended_strategy}</div>
    </div>
    <div class="insight-card">
        <div class="insight-title">📊 Segment Revenue Share</div>
        <div class="insight-desc">
    """, unsafe_allow_html=True)

    # Revenue share mini chart
    revenue_share = filtered_df.groupby('Segment')['TotalSpent'].sum().sort_values(ascending=False)
    for seg, rev in revenue_share.items():
        pct = rev / revenue_share.sum() * 100
        st.markdown(f"""
        <div style="display:flex; justify-content:space-between; margin:3px 0;">
            <span style="font-size:0.8rem;">{seg}</span>
            <span style="font-size:0.8rem; font-weight:600;">{pct:.1f}%</span>
        </div>
        <div style="background:#e9ecef; border-radius:4px; height:6px;">
            <div style="background:linear-gradient(90deg, #667eea, #764ba2); 
                        width:{pct}%; height:6px; border-radius:4px;"></div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("</div></div>", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# SEGMENT STATISTICS TABLE
# ─────────────────────────────────────────────────────────────────────────────
st.markdown('<div class="section-header">📋 Segment Statistics Summary</div>', unsafe_allow_html=True)

# Prepare display stats
stats_display = segment_stats.copy()
stats_display.columns = ['Segment', 'Avg Age', 'Age Std', 'Avg Income', 'Income Std',
                         'Avg Score', 'Score Std', 'Avg Spent', 'Spent Std', 'Total Revenue',
                         'Avg Purchases', 'Purchase Std', 'Customer Count']

# Format currency columns
for col in ['Avg Income', 'Avg Spent', 'Total Revenue']:
    stats_display[col] = stats_display[col].apply(lambda x: f"${x:,.0f}")

st.dataframe(stats_display, use_container_width=True, hide_index=True)

# ─────────────────────────────────────────────────────────────────────────────
# SEARCHABLE DATA TABLE
# ─────────────────────────────────────────────────────────────────────────────
st.markdown('<div class="section-header">🔍 Customer Data Explorer</div>', unsafe_allow_html=True)

# Search functionality
search_term = st.text_input("🔎 Search by CustomerID, Name pattern, or any value...", "")

if search_term:
    search_df = filtered_df[filtered_df.astype(str).apply(
        lambda x: x.str.contains(search_term, case=False, na=False)).any(axis=1)]
else:
    search_df = filtered_df

# Display table with pagination-like behavior
st.dataframe(
    search_df[['CustomerID', 'Age', 'Gender', 'AnnualIncome', 'SpendingScore', 
               'TotalSpent', 'PurchaseCount', 'Region', 'Segment']],
    use_container_width=True,
    hide_index=True,
    column_config={
        "CustomerID": st.column_config.TextColumn("Customer ID", width="medium"),
        "Age": st.column_config.NumberColumn("Age", format="%d"),
        "Gender": st.column_config.TextColumn("Gender"),
        "AnnualIncome": st.column_config.NumberColumn("Annual Income", format="$%d"),
        "SpendingScore": st.column_config.NumberColumn("Spending Score", format="%d"),
        "TotalSpent": st.column_config.NumberColumn("Total Spent", format="$%d"),
        "PurchaseCount": st.column_config.NumberColumn("Purchases", format="%d"),
        "Region": st.column_config.TextColumn("Region"),
        "Segment": st.column_config.TextColumn("Segment")
    }
)

st.markdown(f"<p style='color:#6c757d; font-size:0.85rem;'>Showing {len(search_df)} of {len(filtered_df)} filtered records</p>", 
            unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# PREPROCESSING REPORT
# ─────────────────────────────────────────────────────────────────────────────
with st.expander("📄 View Data Preprocessing Report"):
    st.code(get_preprocessing_report(prep_summary), language=None)

# ─────────────────────────────────────────────────────────────────────────────
# FOOTER
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="footer">
    <p>🤖 Customer Segmentation Project | Built with Python, Scikit-Learn, Plotly & Streamlit</p>
    <p>Machine Learning Approach: K-Means Clustering | Elbow Method for Optimal K Selection</p>
    <p>© 2026 Customer Analytics Team</p>
</div>
""", unsafe_allow_html=True)
