# 🎯 Customer Segmentation & Customer Analytics Dashboard

> **A production-ready Machine Learning project for customer segmentation using K-Means Clustering, featuring an interactive Streamlit dashboard with business insights and export capabilities.**

---

## 📋 Project Overview

This project implements a complete **Customer Segmentation pipeline** that:

- Generates a realistic dataset of **1,000 customers** with demographics and purchasing behavior
- Preprocesses data (handles missing values, removes duplicates, normalizes features)
- Applies **K-Means Clustering** to segment customers into 5 meaningful business categories
- Provides an **interactive analytics dashboard** with KPIs, visualizations, and business insights
- Supports **CSV and Excel export** for further analysis

**Perfect for:** Data Science internships, portfolio projects, and business analytics demonstrations.

---

## ✨ Features

### 🔧 Data Processing
- **Missing Value Imputation** — Median-based filling for Age and AnnualIncome
- **Duplicate Removal** — Automatic deduplication by CustomerID
- **Feature Normalization** — StandardScaler (Z-score) for clustering features
- **Preprocessing Summary Report** — Detailed audit trail of data transformations

### 🤖 Machine Learning
- **K-Means Clustering** with 5 customer segments
- **Elbow Method** for optimal cluster number determination
- **Silhouette Score Analysis** for cluster quality validation
- **5 Business-Relevant Segments:**
  - 🏆 **Premium Customers** — Highest spenders, top revenue contributors
  - 💎 **Loyal Customers** — High purchase frequency, strong engagement
  - 🚀 **High Potential Customers** — High income, moderate spending (upsell targets)
  - 👥 **Regular Customers** — Average metrics, stable base
  - 💰 **Budget Customers** — Price-sensitive, value seekers

### 📊 Interactive Dashboard
- **4 KPI Cards** — Total Customers, Average Spending, Active Segments, Highest Value Segment
- **6 Interactive Plotly Charts:**
  - Segment Distribution (Bar Chart)
  - Customer Count by Region (Bar Chart)
  - Average Spending by Segment (Horizontal Bar)
  - Gender Distribution (Donut Pie Chart)
  - Income vs Spending Scatter Plot (colored by segment, sized by purchases)
  - Age Distribution Histogram (with box plot overlay)
- **Elbow Method Visualization** — Inertia and Silhouette Score dual charts

### 🔍 Advanced Filtering
- **Sidebar Filters:** Segment, Region, Gender, Age Range
- **Real-time Dashboard Updates** — All KPIs and charts update instantly
- **Searchable Data Table** — Full-text search across all columns with sorting

### 💡 Business Insights
- Largest customer segment identification
- Highest and lowest spending segments
- Top region by customer count
- Revenue share breakdown by segment
- **AI-generated marketing strategy recommendations** per segment

### 📁 Export Features
- **CSV Export** — One-click download of filtered data
- **Excel Export** — Multi-sheet workbook with customer data and segment statistics

---

## 🛠️ Technologies Used

| Technology | Purpose |
|------------|---------|
| **Python 3.11+** | Core programming language |
| **Pandas** | Data manipulation and analysis |
| **NumPy** | Numerical computations |
| **Scikit-Learn** | K-Means clustering, StandardScaler, Silhouette Score |
| **Plotly** | Interactive, publication-quality visualizations |
| **Streamlit** | Rapid dashboard development and deployment |
| **OpenPyXL** | Excel file generation and export |

---

## 🤖 Machine Learning Approach

### Algorithm: K-Means Clustering

```
Features Used for Clustering:
├── Age              → Customer life stage
├── AnnualIncome     → Purchasing power
├── SpendingScore    → Spending behavior (1-100)
├── TotalSpent       → Historical spending
└── PurchaseCount    → Engagement frequency
```

### Optimal Cluster Selection

1. **Elbow Method** — Plots Within-Cluster Sum of Squares (WCSS) vs. K
2. **Silhouette Score** — Measures cluster separation quality
3. **Selected K = 5** — Balances interpretability and business relevance

### Segment Assignment Logic

Clusters are sorted by average total spending and assigned business labels:
- **Rank 1** → Premium Customers
- **Rank 2** → Loyal Customers
- **Rank 3** → High Potential Customers
- **Rank 4** → Regular Customers
- **Rank 5** → Budget Customers

---

## 📸 Dashboard Screenshots

> *Screenshots to be added after deployment*

| View | Description |
|------|-------------|
| **KPI Overview** | Top-level metrics cards with gradient styling |
| **Segment Analysis** | Distribution and spending analysis charts |
| **Demographics** | Gender, age, and regional breakdowns |
| **Scatter Analysis** | Income vs. spending with segment coloring |
| **Business Insights** | Auto-generated recommendations cards |
| **Data Explorer** | Searchable, sortable customer table |

---

## 🚀 Installation & Setup

### Prerequisites
- Python 3.11 or higher
- pip package manager

### Step 1: Clone or Download the Project

```bash
cd CustomerSegmentation
```

### Step 2: Create Virtual Environment (Recommended)

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS/Linux
source venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Run the Application

```bash
streamlit run app.py
```

The dashboard will open automatically in your browser at `http://localhost:8501`.

---

## 📁 Project Structure

```
CustomerSegmentation/
│
├── app.py                    # Main Streamlit dashboard application
├── clustering.py             # K-Means clustering implementation
├── preprocessing.py          # Data cleaning and normalization pipeline
├── customer_data.csv         # Generated customer dataset (1000 records)
├── requirements.txt          # Python dependencies
├── README.md                 # Project documentation
│
├── assets/                   # Static assets (logos, icons, etc.)
│
└── screenshots/              # Dashboard screenshots for documentation
```

---

## 💼 Business Insights

### Segment Profiles

| Segment | Characteristics | Marketing Strategy |
|-----------|----------------|-------------------|
| **Premium Customers** | High income, high spending, low purchase count (big ticket items) | VIP programs, exclusive launches, concierge services |
| **Loyal Customers** | Moderate income, high purchase frequency, consistent spending | Referral rewards, subscriptions, community programs |
| **High Potential** | High income, moderate spending, high scores | Upselling, personalized offers, financing options |
| **Regular Customers** | Average across all metrics | Frequency rewards, seasonal promotions, bundles |
| **Budget Customers** | Low income, low spending, price-sensitive | Discounts, clearance sales, entry-level products |

### Key Findings (Sample)
- **Largest Segment:** Regular Customers (~20-25% of base)
- **Highest Value:** Premium Customers drive disproportionate revenue
- **Growth Opportunity:** High Potential Customers represent untapped revenue
- **Regional Patterns:** Even distribution with slight variations by region

---

## 🌐 Deployment

### Streamlit Community Cloud

1. Push code to a GitHub repository
2. Connect repository to [Streamlit Community Cloud](https://streamlit.io/cloud)
3. Set `app.py` as the main file
4. Deploy — no additional configuration needed!

### Local Deployment

The project is fully self-contained and runs locally without any external API dependencies.

---

## 📝 License

This project is created for educational and portfolio purposes.

---

## 🙏 Acknowledgments

- **Scikit-Learn** for robust ML implementations
- **Plotly** for beautiful interactive visualizations
- **Streamlit** for making dashboard development effortless
- **OpenPyXL** for Excel export functionality

---

<div align="center">
  <p><strong>Built with ❤️ for Data Science & Business Analytics</strong></p>
  <p>Machine Learning | Customer Analytics | Interactive Dashboards</p>
</div>
