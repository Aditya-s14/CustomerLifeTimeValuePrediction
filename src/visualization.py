"""
TEAM MEMBER 4: Visualization & EDA Module
==========================================
Responsibilities:
- Exploratory Data Analysis visualizations
- RFM cluster visualizations
- Elbow method plots for optimal clusters
- Model evaluation visualizations
- Customer segment analysis charts
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objs as go
import plotly.offline as pyoff
from typing import Optional, Dict, List, Tuple
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent.parent))
from config import config


class Visualizer:
    """
    Handles all visualization and EDA tasks for the CLV project.
    """
    
    def __init__(self, style: str = 'whitegrid', figsize: Tuple[int, int] = (12, 6), save_dir: str = None):
        """
        Initialize the visualizer.
        
        Args:
            style: Seaborn style to use
            figsize: Default figure size
            save_dir: Directory to save visualizations (None = display only)
        """
        self.figsize = figsize
        self.save_dir = Path(save_dir) if save_dir else config.OUTPUT_DIR / "visualizations"
        self.save_dir.mkdir(parents=True, exist_ok=True)
        
        sns.set(style=style, context="notebook")
        plt.rcParams['figure.figsize'] = figsize
        
        # Initialize plotly for notebook mode (silent fail if not in notebook)
        try:
            pyoff.init_notebook_mode(connected=True)
        except:
            pass
    
    def _save_fig(self, filename: str):
        """Save the current figure to file."""
        filepath = self.save_dir / filename
        plt.savefig(filepath, dpi=150, bbox_inches='tight', facecolor='white')
        print(f"  Saved: {filepath}")
        plt.close()
        
    def plot_data_overview(self, df: pd.DataFrame, title: str = "Dataset Overview"):
        """
        Create overview visualizations for a dataset.
        
        Args:
            df: DataFrame to visualize
            title: Title for the plot
        """
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle(title, fontsize=16, fontweight='bold')
        
        # Missing values
        missing = df.isnull().sum()
        missing = missing[missing > 0]
        if len(missing) > 0:
            axes[0, 0].barh(missing.index, missing.values, color='coral')
            axes[0, 0].set_title('Missing Values')
            axes[0, 0].set_xlabel('Count')
        else:
            axes[0, 0].text(0.5, 0.5, 'No Missing Values', ha='center', va='center', fontsize=14)
            axes[0, 0].set_title('Missing Values')
        
        # Data types
        dtype_counts = df.dtypes.value_counts()
        axes[0, 1].pie(dtype_counts.values, labels=dtype_counts.index.astype(str), 
                       autopct='%1.1f%%', startangle=90)
        axes[0, 1].set_title('Data Types Distribution')
        
        # Numeric columns distribution
        numeric_cols = df.select_dtypes(include=[np.number]).columns[:4]
        if len(numeric_cols) > 0:
            for i, col in enumerate(numeric_cols):
                row, col_idx = divmod(i, 2)
                if row == 0:
                    continue
                sns.histplot(df[col].dropna(), ax=axes[1, col_idx], kde=True)
                axes[1, col_idx].set_title(f'{col} Distribution')
        
        plt.tight_layout()
        self._save_fig("01_data_overview.png")
        
    def plot_correlation_matrix(
        self, 
        df: pd.DataFrame, 
        title: str = "Correlation Matrix",
        figsize: Tuple[int, int] = None
    ):
        """
        Plot correlation heatmap for numeric columns.
        
        Args:
            df: DataFrame with numeric columns
            title: Plot title
            figsize: Figure size
        """
        figsize = figsize or (12, 10)
        
        numeric_df = df.select_dtypes(include=[np.number])
        corr_matrix = numeric_df.corr()
        
        plt.figure(figsize=figsize)
        mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
        sns.heatmap(
            corr_matrix, 
            mask=mask,
            annot=True, 
            fmt='.2f', 
            cmap='coolwarm',
            center=0,
            linewidths=0.5
        )
        plt.title(title, fontsize=14, fontweight='bold')
        plt.tight_layout()
        self._save_fig("02_correlation_matrix.png")
        
    def plot_elbow_method(
        self, 
        sse_dict: Dict[int, float], 
        title: str = "Elbow Method",
        optimal_k: int = None
    ):
        """
        Plot elbow curve for K-means clustering.
        
        Args:
            sse_dict: Dictionary of {k: inertia}
            title: Plot title
            optimal_k: Highlight optimal k if known
        """
        plt.figure(figsize=self.figsize)
        
        k_values = list(sse_dict.keys())
        sse_values = list(sse_dict.values())
        
        plt.plot(k_values, sse_values, 'bo-', linewidth=2, markersize=8)
        
        if optimal_k:
            plt.axvline(x=optimal_k, color='r', linestyle='--', label=f'Optimal k = {optimal_k}')
            plt.legend()
        
        plt.xlabel('Number of Clusters (k)', fontsize=12)
        plt.ylabel('Sum of Squared Errors (Inertia)', fontsize=12)
        plt.title(title, fontsize=14, fontweight='bold')
        plt.xticks(k_values)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        self._save_fig("03_elbow_method.png")
        
    def plot_rfm_distributions(self, customer_df: pd.DataFrame):
        """
        Plot distributions of RFM metrics.
        
        Args:
            customer_df: DataFrame with Recency, Frequency, Revenue columns
        """
        fig, axes = plt.subplots(1, 3, figsize=(16, 5))
        
        metrics = ['Recency', 'Frequency', 'Revenue']
        colors = ['#FF6B6B', '#4ECDC4', '#45B7D1']
        
        for ax, metric, color in zip(axes, metrics, colors):
            if metric in customer_df.columns:
                sns.histplot(customer_df[metric], ax=ax, kde=True, color=color)
                ax.set_title(f'{metric} Distribution', fontsize=12, fontweight='bold')
                ax.set_xlabel(metric)
                
                # Add statistics
                mean_val = customer_df[metric].mean()
                median_val = customer_df[metric].median()
                ax.axvline(mean_val, color='red', linestyle='--', label=f'Mean: {mean_val:.0f}')
                ax.axvline(median_val, color='blue', linestyle='--', label=f'Median: {median_val:.0f}')
                ax.legend()
        
        plt.suptitle('RFM Metrics Distribution', fontsize=14, fontweight='bold')
        plt.tight_layout()
        self._save_fig("04_rfm_distributions.png")
        
    def plot_rfm_clusters(self, customer_df: pd.DataFrame):
        """
        Plot RFM cluster analysis.
        
        Args:
            customer_df: DataFrame with RFM clusters
        """
        fig, axes = plt.subplots(1, 3, figsize=(16, 5))
        
        cluster_cols = ['RecencyCluster', 'FrequencyCluster', 'RevenueCluster']
        metric_cols = ['Recency', 'Frequency', 'Revenue']
        
        for ax, cluster_col, metric_col in zip(axes, cluster_cols, metric_cols):
            if cluster_col in customer_df.columns:
                customer_df.boxplot(column=metric_col, by=cluster_col, ax=ax)
                ax.set_title(f'{metric_col} by {cluster_col}', fontsize=12)
                ax.set_xlabel('Cluster')
                ax.set_ylabel(metric_col)
        
        plt.suptitle('RFM Cluster Analysis', fontsize=14, fontweight='bold')
        plt.tight_layout()
        self._save_fig("05_rfm_clusters.png")
        
    def plot_segment_distribution(self, customer_df: pd.DataFrame):
        """
        Plot customer segment distribution.
        
        Args:
            customer_df: DataFrame with Segment column
        """
        if 'Segment' not in customer_df.columns:
            print("Segment column not found!")
            return
            
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Pie chart
        segment_counts = customer_df['Segment'].value_counts()
        colors = ['#FF6B6B', '#FFE66D', '#4ECDC4']
        axes[0].pie(
            segment_counts.values, 
            labels=segment_counts.index,
            autopct='%1.1f%%',
            colors=colors,
            explode=[0.05] * len(segment_counts),
            shadow=True
        )
        axes[0].set_title('Customer Segment Distribution', fontsize=12, fontweight='bold')
        
        # Bar chart with RFM means
        segment_stats = customer_df.groupby('Segment')[['Recency', 'Frequency', 'Revenue']].mean()
        segment_stats_norm = segment_stats.div(segment_stats.max())  # Normalize for comparison
        segment_stats_norm.plot(kind='bar', ax=axes[1], color=['#FF6B6B', '#4ECDC4', '#45B7D1'])
        axes[1].set_title('Normalized RFM Metrics by Segment', fontsize=12, fontweight='bold')
        axes[1].set_xlabel('Segment')
        axes[1].set_ylabel('Normalized Value')
        axes[1].legend(title='Metric')
        axes[1].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        self._save_fig("06_segment_distribution.png")
        
    def plot_ltv_analysis(
        self, 
        df: pd.DataFrame,
        revenue_column: str = 'FutureRevenue',
        segment_column: str = 'Segment'
    ):
        """
        Plot LTV analysis visualizations.
        
        Args:
            df: DataFrame with LTV data
            revenue_column: Name of revenue column
            segment_column: Name of segment column
        """
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Revenue histogram
        sns.histplot(df[revenue_column], ax=axes[0], kde=True, color='#45B7D1')
        axes[0].set_title('Future Revenue Distribution', fontsize=12, fontweight='bold')
        axes[0].set_xlabel('Revenue')
        
        # Revenue by segment
        if segment_column in df.columns:
            df.boxplot(column=revenue_column, by=segment_column, ax=axes[1])
            axes[1].set_title('Future Revenue by Segment', fontsize=12, fontweight='bold')
            axes[1].set_xlabel('Segment')
            axes[1].set_ylabel('Revenue')
        
        plt.suptitle('')  # Remove automatic title from boxplot
        plt.tight_layout()
        self._save_fig("07_ltv_analysis.png")
        
    def plot_ltv_scatter_plotly(
        self, 
        df: pd.DataFrame,
        x_column: str = 'OverallScore',
        y_column: str = 'FutureRevenue',
        segment_column: str = 'Segment'
    ):
        """
        Create interactive scatter plot of LTV vs RFM Score using Plotly.
        
        Args:
            df: DataFrame with LTV data
            x_column: Column for x-axis
            y_column: Column for y-axis
            segment_column: Column for coloring points
        """
        segments = df[segment_column].unique()
        colors = {'Low-Value': 'blue', 'Mid-Value': 'green', 'High-Value': 'red'}
        sizes = {'Low-Value': 7, 'Mid-Value': 9, 'High-Value': 11}
        
        plot_data = []
        
        for segment in segments:
            segment_df = df[df[segment_column] == segment]
            trace = go.Scatter(
                x=segment_df[x_column],
                y=segment_df[y_column],
                mode='markers',
                name=segment,
                marker=dict(
                    size=sizes.get(segment, 8),
                    color=colors.get(segment, 'gray'),
                    opacity=0.7,
                    line=dict(width=1)
                )
            )
            plot_data.append(trace)
        
        layout = go.Layout(
            title='Customer LTV vs RFM Score',
            xaxis=dict(title=x_column),
            yaxis=dict(title=y_column),
            hovermode='closest'
        )
        
        fig = go.Figure(data=plot_data, layout=layout)
        
        # Save as HTML file
        filepath = self.save_dir / "08_ltv_scatter_interactive.html"
        pyoff.plot(fig, filename=str(filepath), auto_open=False)
        print(f"  Saved: {filepath}")
        
    def plot_confusion_matrix(
        self, 
        cm: np.ndarray, 
        labels: List[str] = None,
        title: str = "Confusion Matrix"
    ):
        """
        Plot confusion matrix heatmap.
        
        Args:
            cm: Confusion matrix array
            labels: Class labels
            title: Plot title
        """
        if labels is None:
            labels = [f'Cluster {i}' for i in range(len(cm))]
            
        plt.figure(figsize=(8, 6))
        sns.heatmap(
            cm, 
            annot=True, 
            fmt='d', 
            cmap='Blues',
            xticklabels=labels,
            yticklabels=labels
        )
        plt.title(title, fontsize=14, fontweight='bold')
        plt.xlabel('Predicted', fontsize=12)
        plt.ylabel('Actual', fontsize=12)
        plt.tight_layout()
        self._save_fig("09_confusion_matrix.png")
        
    def plot_feature_importance(
        self, 
        importance_df: pd.DataFrame,
        top_n: int = 10,
        title: str = "Feature Importance"
    ):
        """
        Plot feature importance bar chart.
        
        Args:
            importance_df: DataFrame with 'feature' and 'importance' columns
            top_n: Number of top features to show
            title: Plot title
        """
        top_features = importance_df.head(top_n)
        
        plt.figure(figsize=(10, 6))
        colors = plt.cm.viridis(np.linspace(0.2, 0.8, len(top_features)))
        
        bars = plt.barh(
            top_features['feature'], 
            top_features['importance'],
            color=colors
        )
        
        plt.xlabel('Importance', fontsize=12)
        plt.ylabel('Feature', fontsize=12)
        plt.title(title, fontsize=14, fontweight='bold')
        plt.gca().invert_yaxis()
        plt.tight_layout()
        self._save_fig("10_feature_importance.png")
        
    def plot_model_performance(
        self, 
        classification_report: Dict,
        title: str = "Model Performance by Class"
    ):
        """
        Visualize classification report metrics.
        
        Args:
            classification_report: Output from sklearn classification_report with output_dict=True
            title: Plot title
        """
        # Extract per-class metrics
        classes = [k for k in classification_report.keys() if k not in ['accuracy', 'macro avg', 'weighted avg']]
        metrics = ['precision', 'recall', 'f1-score']
        
        data = []
        for cls in classes:
            for metric in metrics:
                data.append({
                    'Class': f'Cluster {cls}',
                    'Metric': metric.title(),
                    'Value': classification_report[cls][metric]
                })
        
        df = pd.DataFrame(data)
        
        plt.figure(figsize=(10, 6))
        sns.barplot(data=df, x='Class', y='Value', hue='Metric', palette='viridis')
        plt.title(title, fontsize=14, fontweight='bold')
        plt.ylabel('Score', fontsize=12)
        plt.xlabel('LTV Cluster', fontsize=12)
        plt.legend(title='Metric')
        plt.ylim(0, 1.1)
        plt.tight_layout()
        self._save_fig("11_model_performance.png")
        
    def run_eda_pipeline(self, df: pd.DataFrame, df_name: str = "Dataset"):
        """
        Run complete EDA visualization pipeline.
        
        Args:
            df: DataFrame to analyze
            df_name: Name for the dataset
        """
        print("\n" + "="*50)
        print(f"EXPLORATORY DATA ANALYSIS: {df_name}")
        print("="*50 + "\n")
        
        # Basic info
        print(f"Shape: {df.shape}")
        print(f"Columns: {list(df.columns)}")
        print(f"\nData Types:\n{df.dtypes}")
        print(f"\nMissing Values:\n{df.isnull().sum()}")
        
        # Summary statistics
        print(f"\nNumeric Summary:")
        print(df.describe())
        
        # Visualizations
        self.plot_data_overview(df, f"{df_name} Overview")
        self.plot_correlation_matrix(df)
        
        print("\nEDA Complete!")


if __name__ == "__main__":
    # Generate all visualizations for demonstration
    from data_preprocessing import DataPreprocessor
    from rfm_analysis import RFMAnalyzer
    from clv_model import CLVModel
    
    print("\n" + "="*60)
    print("   GENERATING ALL VISUALIZATIONS FOR DEMONSTRATION")
    print("="*60 + "\n")
    
    # Step 1: Load and preprocess data
    print("Step 1: Loading and preprocessing data...")
    preprocessor = DataPreprocessor("customer_segmentation.csv")
    transaction_data = preprocessor.run_preprocessing_pipeline()
    
    # Step 2: Run RFM analysis
    print("\nStep 2: Running RFM analysis...")
    rfm_analyzer = RFMAnalyzer()
    customer_data = rfm_analyzer.run_rfm_pipeline(transaction_data)
    
    # Step 3: Train CLV model
    print("\nStep 3: Training CLV model...")
    clv_model = CLVModel()
    results = clv_model.run_training_pipeline(customer_data, transaction_data)
    
    # Step 4: Create all visualizations
    print("\n" + "="*60)
    print("   SAVING VISUALIZATIONS")
    print("="*60 + "\n")
    
    visualizer = Visualizer()
    print(f"Output directory: {visualizer.save_dir}\n")
    
    # Data overview and correlation
    print("Creating EDA visualizations...")
    visualizer.plot_data_overview(customer_data, "Customer RFM Data Overview")
    visualizer.plot_correlation_matrix(customer_data)
    
    # RFM visualizations
    print("\nCreating RFM visualizations...")
    visualizer.plot_rfm_distributions(customer_data)
    visualizer.plot_rfm_clusters(customer_data)
    visualizer.plot_segment_distribution(customer_data)
    
    # LTV visualizations
    print("\nCreating LTV visualizations...")
    if clv_model.training_data is not None:
        visualizer.plot_ltv_analysis(clv_model.training_data)
        visualizer.plot_ltv_scatter_plotly(clv_model.training_data)
    
    # Model performance visualizations
    print("\nCreating model performance visualizations...")
    visualizer.plot_confusion_matrix(
        results['evaluation']['confusion_matrix'],
        labels=[f'Cluster {i}' for i in range(3)]
    )
    visualizer.plot_feature_importance(results['feature_importance'])
    visualizer.plot_model_performance(results['evaluation']['classification_report'])
    
    print("\n" + "="*60)
    print("   ALL VISUALIZATIONS SAVED SUCCESSFULLY!")
    print("="*60)
    print(f"\nVisualization files saved to: {visualizer.save_dir}")
    print("\nFiles generated:")
    for f in sorted(visualizer.save_dir.glob("*")):
        print(f"  - {f.name}")

