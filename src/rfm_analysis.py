"""
TEAM MEMBER 2: RFM Analysis & Clustering Module
================================================
Responsibilities:
- Calculate Recency, Frequency, Monetary metrics
- Apply K-means clustering to each RFM component
- Create customer segments based on RFM scores
- Order clusters for consistent interpretation
"""

import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from typing import Optional, Tuple, Dict
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent.parent))
from config import config


class RFMAnalyzer:
    """
    Performs RFM (Recency, Frequency, Monetary) analysis and customer segmentation.
    """
    
    def __init__(self):
        """Initialize the RFM Analyzer."""
        self.customer_data: Optional[pd.DataFrame] = None
        self.recency_kmeans: Optional[KMeans] = None
        self.frequency_kmeans: Optional[KMeans] = None
        self.revenue_kmeans: Optional[KMeans] = None
        
    def calculate_recency(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate recency for each customer.
        Recency = Days since last purchase.
        
        Args:
            df: Transaction DataFrame with CustomerID and InvoiceDate
            
        Returns:
            DataFrame with CustomerID and Recency
        """
        # Get the max purchase date for each customer
        recency_df = df.groupby('CustomerID')['InvoiceDate'].max().reset_index()
        recency_df.columns = ['CustomerID', 'MaxPurchaseDate']
        
        # Calculate days since last purchase (relative to dataset's max date)
        max_date = recency_df['MaxPurchaseDate'].max()
        recency_df['Recency'] = (max_date - recency_df['MaxPurchaseDate']).dt.days
        
        print(f"Recency calculated for {len(recency_df):,} customers")
        print(f"  Min: {recency_df['Recency'].min()} days")
        print(f"  Max: {recency_df['Recency'].max()} days")
        print(f"  Mean: {recency_df['Recency'].mean():.1f} days")
        
        return recency_df[['CustomerID', 'Recency']]
    
    def calculate_frequency(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate frequency for each customer.
        Frequency = Number of transactions.
        
        Args:
            df: Transaction DataFrame with CustomerID
            
        Returns:
            DataFrame with CustomerID and Frequency
        """
        frequency_df = df.groupby('CustomerID')['InvoiceDate'].count().reset_index()
        frequency_df.columns = ['CustomerID', 'Frequency']
        
        print(f"Frequency calculated for {len(frequency_df):,} customers")
        print(f"  Min: {frequency_df['Frequency'].min()} orders")
        print(f"  Max: {frequency_df['Frequency'].max()} orders")
        print(f"  Mean: {frequency_df['Frequency'].mean():.1f} orders")
        
        return frequency_df
    
    def calculate_monetary(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate monetary value for each customer.
        Monetary = Total revenue generated.
        
        Args:
            df: Transaction DataFrame with CustomerID, UnitPrice, Quantity
            
        Returns:
            DataFrame with CustomerID and Revenue
        """
        # Ensure Revenue column exists
        if 'Revenue' not in df.columns:
            df = df.copy()
            df['Revenue'] = df['UnitPrice'] * df['Quantity']
        
        monetary_df = df.groupby('CustomerID')['Revenue'].sum().reset_index()
        
        print(f"Monetary value calculated for {len(monetary_df):,} customers")
        print(f"  Min: ${monetary_df['Revenue'].min():.2f}")
        print(f"  Max: ${monetary_df['Revenue'].max():.2f}")
        print(f"  Mean: ${monetary_df['Revenue'].mean():.2f}")
        
        return monetary_df
    
    def find_optimal_clusters(
        self, 
        data: pd.DataFrame, 
        column: str, 
        max_clusters: int = 10
    ) -> Dict[int, float]:
        """
        Find optimal number of clusters using Elbow Method.
        
        Args:
            data: DataFrame containing the column to cluster
            column: Column name to cluster
            max_clusters: Maximum number of clusters to try
            
        Returns:
            Dictionary of {n_clusters: inertia}
        """
        sse = {}
        X = data[[column]].copy()
        
        for k in range(1, max_clusters):
            kmeans = KMeans(n_clusters=k, max_iter=config.KMEANS_MAX_ITER, random_state=42)
            kmeans.fit(X)
            sse[k] = kmeans.inertia_
            
        return sse
    
    def apply_clustering(
        self, 
        df: pd.DataFrame, 
        column: str, 
        n_clusters: int,
        cluster_name: str
    ) -> Tuple[pd.DataFrame, KMeans]:
        """
        Apply K-means clustering to a column.
        
        Args:
            df: DataFrame containing the column
            column: Column to cluster
            n_clusters: Number of clusters
            cluster_name: Name for the cluster column
            
        Returns:
            Tuple of (DataFrame with cluster column, fitted KMeans model)
        """
        df = df.copy()
        
        kmeans = KMeans(n_clusters=n_clusters, max_iter=config.KMEANS_MAX_ITER, random_state=42)
        df[cluster_name] = kmeans.fit_predict(df[[column]])
        
        print(f"\n{cluster_name} created with {n_clusters} clusters")
        
        return df, kmeans
    
    def order_clusters(
        self, 
        df: pd.DataFrame, 
        cluster_column: str, 
        target_column: str, 
        ascending: bool = True
    ) -> pd.DataFrame:
        """
        Reorder cluster numbers so higher numbers mean better values.
        
        Args:
            df: DataFrame with cluster assignments
            cluster_column: Name of cluster column
            target_column: Column used for ordering
            ascending: If True, higher cluster = higher target value
            
        Returns:
            DataFrame with reordered clusters
        """
        df = df.copy()
        
        # Calculate mean of target for each cluster
        cluster_means = df.groupby(cluster_column)[target_column].mean().reset_index()
        cluster_means = cluster_means.sort_values(by=target_column, ascending=ascending)
        cluster_means = cluster_means.reset_index(drop=True)
        cluster_means['new_cluster'] = cluster_means.index
        
        # Create mapping and apply
        mapping = dict(zip(cluster_means[cluster_column], cluster_means['new_cluster']))
        df[cluster_column] = df[cluster_column].map(mapping)
        
        return df
    
    def create_rfm_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create complete RFM features for all customers.
        
        Args:
            df: Transaction DataFrame
            
        Returns:
            Customer-level DataFrame with RFM metrics
        """
        print("\n" + "="*50)
        print("CALCULATING RFM METRICS")
        print("="*50)
        
        # Initialize customer dataframe
        customer_df = pd.DataFrame({'CustomerID': df['CustomerID'].unique()})
        
        # Calculate and merge Recency
        recency_df = self.calculate_recency(df)
        customer_df = customer_df.merge(recency_df, on='CustomerID', how='left')
        
        # Calculate and merge Frequency
        frequency_df = self.calculate_frequency(df)
        customer_df = customer_df.merge(frequency_df, on='CustomerID', how='left')
        
        # Calculate and merge Monetary
        monetary_df = self.calculate_monetary(df)
        customer_df = customer_df.merge(monetary_df, on='CustomerID', how='left')
        
        self.customer_data = customer_df
        return customer_df
    
    def apply_rfm_clustering(
        self, 
        df: Optional[pd.DataFrame] = None,
        recency_clusters: int = None,
        frequency_clusters: int = None,
        revenue_clusters: int = None
    ) -> pd.DataFrame:
        """
        Apply K-means clustering to all RFM components.
        
        Args:
            df: Customer DataFrame with RFM metrics
            recency_clusters: Number of recency clusters
            frequency_clusters: Number of frequency clusters
            revenue_clusters: Number of revenue clusters
            
        Returns:
            DataFrame with cluster assignments
        """
        if df is None:
            df = self.customer_data.copy()
        else:
            df = df.copy()
            
        # Use config defaults if not specified
        recency_clusters = recency_clusters or config.RECENCY_CLUSTERS
        frequency_clusters = frequency_clusters or config.FREQUENCY_CLUSTERS
        revenue_clusters = revenue_clusters or config.REVENUE_CLUSTERS
        
        print("\n" + "="*50)
        print("APPLYING RFM CLUSTERING")
        print("="*50)
        
        # Recency clustering (lower is better, so ascending=False for ordering)
        df, self.recency_kmeans = self.apply_clustering(
            df, 'Recency', recency_clusters, 'RecencyCluster'
        )
        df = self.order_clusters(df, 'RecencyCluster', 'Recency', ascending=False)
        
        # Frequency clustering (higher is better)
        df, self.frequency_kmeans = self.apply_clustering(
            df, 'Frequency', frequency_clusters, 'FrequencyCluster'
        )
        df = self.order_clusters(df, 'FrequencyCluster', 'Frequency', ascending=True)
        
        # Revenue clustering (higher is better)
        df, self.revenue_kmeans = self.apply_clustering(
            df, 'Revenue', revenue_clusters, 'RevenueCluster'
        )
        df = self.order_clusters(df, 'RevenueCluster', 'Revenue', ascending=True)
        
        self.customer_data = df
        return df
    
    def calculate_overall_score(self, df: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        """
        Calculate overall RFM score by summing cluster values.
        
        Args:
            df: DataFrame with cluster assignments
            
        Returns:
            DataFrame with OverallScore
        """
        if df is None:
            df = self.customer_data.copy()
        else:
            df = df.copy()
            
        df['OverallScore'] = (
            df['RecencyCluster'] + 
            df['FrequencyCluster'] + 
            df['RevenueCluster']
        )
        
        print(f"\nOverall Score range: {df['OverallScore'].min()} - {df['OverallScore'].max()}")
        
        self.customer_data = df
        return df
    
    def assign_segments(
        self, 
        df: Optional[pd.DataFrame] = None,
        low_threshold: int = None,
        high_threshold: int = None
    ) -> pd.DataFrame:
        """
        Assign customer segments based on overall score.
        
        Args:
            df: DataFrame with OverallScore
            low_threshold: Max score for Low-Value segment
            high_threshold: Min score for High-Value segment
            
        Returns:
            DataFrame with Segment column
        """
        if df is None:
            df = self.customer_data.copy()
        else:
            df = df.copy()
            
        low_threshold = low_threshold or config.LOW_VALUE_THRESHOLD
        high_threshold = high_threshold or config.HIGH_VALUE_THRESHOLD
        
        # Assign segments
        df['Segment'] = 'Low-Value'
        df.loc[df['OverallScore'] > low_threshold, 'Segment'] = 'Mid-Value'
        df.loc[df['OverallScore'] > high_threshold, 'Segment'] = 'High-Value'
        
        print("\nCustomer Segments:")
        print(df['Segment'].value_counts())
        
        self.customer_data = df
        return df
    
    def run_rfm_pipeline(self, transaction_df: pd.DataFrame) -> pd.DataFrame:
        """
        Run the complete RFM analysis pipeline.
        
        Args:
            transaction_df: Raw transaction DataFrame
            
        Returns:
            Customer DataFrame with complete RFM analysis
        """
        print("\n" + "="*50)
        print("RUNNING RFM ANALYSIS PIPELINE")
        print("="*50 + "\n")
        
        # Step 1: Create RFM features
        self.create_rfm_features(transaction_df)
        
        # Step 2: Apply clustering
        self.apply_rfm_clustering()
        
        # Step 3: Calculate overall score
        self.calculate_overall_score()
        
        # Step 4: Assign segments
        self.assign_segments()
        
        print("\n" + "="*50)
        print("RFM ANALYSIS COMPLETE")
        print("="*50)
        print(f"\nFinal customer dataset shape: {self.customer_data.shape}")
        
        return self.customer_data
    
    def get_segment_summary(self, df: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        """
        Get summary statistics for each segment.
        
        Args:
            df: Customer DataFrame with segments
            
        Returns:
            Summary DataFrame
        """
        if df is None:
            df = self.customer_data
            
        summary = df.groupby('Segment').agg({
            'Recency': ['mean', 'median'],
            'Frequency': ['mean', 'median'],
            'Revenue': ['mean', 'median', 'sum'],
            'CustomerID': 'count'
        }).round(2)
        
        summary.columns = ['_'.join(col).strip() for col in summary.columns.values]
        summary = summary.rename(columns={'CustomerID_count': 'CustomerCount'})
        
        return summary


if __name__ == "__main__":
    # Test the RFM module with sample data
    from data_preprocessing import DataPreprocessor
    
    preprocessor = DataPreprocessor("customer_segmentation.csv")
    transaction_data = preprocessor.run_preprocessing_pipeline()
    
    rfm_analyzer = RFMAnalyzer()
    customer_data = rfm_analyzer.run_rfm_pipeline(transaction_data)
    
    print("\nSegment Summary:")
    print(rfm_analyzer.get_segment_summary())

