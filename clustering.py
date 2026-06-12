"""
Customer Segmentation - K-Means Clustering Module
==================================================
Implements K-Means clustering with Elbow Method for optimal cluster selection.
Segments customers into 5 meaningful business categories.
"""

import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import warnings
warnings.filterwarnings('ignore')


# Segment label mapping
SEGMENT_LABELS = {
    0: 'Premium Customers',
    1: 'Loyal Customers',
    2: 'Regular Customers',
    3: 'Budget Customers',
    4: 'High Potential Customers'
}


def find_optimal_clusters(df_scaled: pd.DataFrame, features: list, 
                          max_clusters: int = 10) -> dict:
    """
    Determine optimal number of clusters using Elbow Method and Silhouette Score.

    Args:
        df_scaled: Scaled DataFrame with normalized features
        features: List of feature columns for clustering
        max_clusters: Maximum number of clusters to test

    Returns:
        Dictionary containing inertia values and silhouette scores
    """
    X = df_scaled[features].values

    inertia_values = []
    silhouette_scores = []
    cluster_range = range(2, max_clusters + 1)

    for k in cluster_range:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10, max_iter=300)
        kmeans.fit(X)

        inertia_values.append(kmeans.inertia_)
        silhouette_scores.append(silhouette_score(X, kmeans.labels_))

    return {
        'cluster_range': list(cluster_range),
        'inertia': inertia_values,
        'silhouette': silhouette_scores
    }


def apply_kmeans(df: pd.DataFrame, df_scaled: pd.DataFrame, 
                 features: list, n_clusters: int = 5) -> pd.DataFrame:
    """
    Apply K-Means clustering and assign segment labels.

    Args:
        df: Original preprocessed DataFrame
        df_scaled: Scaled DataFrame with normalized features
        features: List of feature columns for clustering
        n_clusters: Number of clusters (default: 5)

    Returns:
        DataFrame with added 'Segment' column containing business labels
    """
    X = df_scaled[features].values

    # Fit K-Means
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10, max_iter=300)
    cluster_labels = kmeans.fit_predict(X)

    # Add cluster labels to original dataframe
    df_result = df.copy()
    df_result['Cluster'] = cluster_labels

    # Analyze clusters to assign meaningful business labels
    # Sort clusters by average spending to assign meaningful names
    cluster_stats = df_result.groupby('Cluster').agg({
        'AnnualIncome': 'mean',
        'SpendingScore': 'mean',
        'TotalSpent': 'mean',
        'PurchaseCount': 'mean',
        'Age': 'mean'
    }).round(2)

    # Assign labels based on cluster characteristics
    # Sort by TotalSpent descending to rank clusters
    sorted_clusters = cluster_stats.sort_values('TotalSpent', ascending=False).index.tolist()

    label_mapping = {
        sorted_clusters[0]: 'Premium Customers',      # Highest spending
        sorted_clusters[1]: 'Loyal Customers',         # High purchase count
        sorted_clusters[2]: 'High Potential Customers', # High income, moderate spending
        sorted_clusters[3]: 'Regular Customers',       # Average metrics
        sorted_clusters[4]: 'Budget Customers'         # Lowest spending
    }

    # Apply labels
    df_result['Segment'] = df_result['Cluster'].map(label_mapping)

    # Store cluster centers for reference
    cluster_centers = kmeans.cluster_centers_

    return df_result, kmeans, cluster_stats


def get_segment_statistics(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate detailed statistics for each customer segment.

    Args:
        df: DataFrame with 'Segment' column

    Returns:
        DataFrame with segment statistics
    """
    stats = df.groupby('Segment').agg({
        'Age': ['mean', 'std'],
        'AnnualIncome': ['mean', 'std'],
        'SpendingScore': ['mean', 'std'],
        'TotalSpent': ['mean', 'std', 'sum'],
        'PurchaseCount': ['mean', 'std'],
        'CustomerID': 'count'
    }).round(2)

    # Flatten column names
    stats.columns = ['_'.join(col).strip() for col in stats.columns.values]
    stats = stats.rename(columns={'CustomerID_count': 'CustomerCount'})
    stats = stats.reset_index()

    return stats


def get_clustering_summary(df: pd.DataFrame, kmeans_model, features: list) -> dict:
    """
    Generate clustering summary statistics.

    Args:
        df: DataFrame with segment labels
        kmeans_model: Fitted KMeans model
        features: List of features used for clustering

    Returns:
        Dictionary with clustering summary
    """
    segment_counts = df['Segment'].value_counts().to_dict()
    total_customers = len(df)

    # Find highest value segment (by total spent)
    segment_spending = df.groupby('Segment')['TotalSpent'].sum().to_dict()
    highest_value_segment = max(segment_spending, key=segment_spending.get)

    # Find largest segment
    largest_segment = max(segment_counts, key=segment_counts.get)

    # Find highest and lowest spending segments (average)
    avg_spending = df.groupby('Segment')['TotalSpent'].mean().to_dict()
    highest_spending = max(avg_spending, key=avg_spending.get)
    lowest_spending = min(avg_spending, key=avg_spending.get)

    # Region with most customers
    region_counts = df['Region'].value_counts().to_dict()
    top_region = max(region_counts, key=region_counts.get)

    return {
        'total_customers': total_customers,
        'n_segments': df['Segment'].nunique(),
        'segment_distribution': segment_counts,
        'highest_value_segment': highest_value_segment,
        'largest_segment': largest_segment,
        'highest_spending_segment': highest_spending,
        'lowest_spending_segment': lowest_spending,
        'top_region': top_region,
        'inertia': kmeans_model.inertia_,
        'features_used': features
    }


if __name__ == "__main__":
    from preprocessing import preprocess_data

    # Test clustering pipeline
    df, df_scaled, summary = preprocess_data("customer_data.csv")
    features = ['Age', 'AnnualIncome', 'SpendingScore', 'TotalSpent', 'PurchaseCount']

    # Find optimal clusters
    elbow_results = find_optimal_clusters(df_scaled, features)
    print("Elbow Method Results:")
    for i, k in enumerate(elbow_results['cluster_range']):
        print(f"  K={k}: Inertia={elbow_results['inertia'][i]:.2f}, "
              f"Silhouette={elbow_results['silhouette'][i]:.3f}")

    # Apply clustering
    df_segmented, kmeans_model, cluster_stats = apply_kmeans(df, df_scaled, features, n_clusters=5)

    print("\nCluster Statistics:")
    print(cluster_stats)

    print("\nSegment Distribution:")
    print(df_segmented['Segment'].value_counts())
