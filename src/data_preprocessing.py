"""
TEAM MEMBER 1: Data Preprocessing Module
=========================================
Responsibilities:
- Loading raw transaction data
- Data cleaning and validation
- Feature engineering (date conversions, derived columns)
- Filtering data by country
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional, Tuple
import sys

sys.path.append(str(Path(__file__).parent.parent))
from config import config


class DataPreprocessor:
    """
    Handles all data loading, cleaning, and initial feature engineering.
    """
    
    def __init__(self, data_path: Optional[str] = None):
        """
        Initialize the preprocessor.
        
        Args:
            data_path: Path to the CSV file. Uses config default if not provided.
        """
        if data_path:
            self.data_path = Path(data_path)
        else:
            self.data_path = config.DATA_DIR / config.RAW_DATA_FILE
        
        self.raw_data: Optional[pd.DataFrame] = None
        self.processed_data: Optional[pd.DataFrame] = None
        
    def load_data(self, encoding: str = 'cp1252') -> pd.DataFrame:
        """
        Load raw transaction data from CSV.
        
        Args:
            encoding: File encoding (default: cp1252 for Windows compatibility)
            
        Returns:
            Raw DataFrame
        """
        print(f"Loading data from: {self.data_path}")
        self.raw_data = pd.read_csv(self.data_path, encoding=encoding)
        print(f"Loaded {len(self.raw_data):,} records")
        return self.raw_data
    
    def clean_data(self, df: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        """
        Clean the raw data by handling missing values and invalid entries.
        
        Args:
            df: DataFrame to clean. Uses raw_data if not provided.
            
        Returns:
            Cleaned DataFrame
        """
        if df is None:
            df = self.raw_data.copy()
        else:
            df = df.copy()
            
        initial_count = len(df)
        
        # Remove rows with missing CustomerID
        df = df.dropna(subset=['CustomerID'])
        
        # Remove rows with invalid quantities (negative or zero for non-returns)
        df = df[df['Quantity'] > 0]
        
        # Remove rows with invalid prices
        df = df[df['UnitPrice'] > 0]
        
        final_count = len(df)
        print(f"Cleaned data: {initial_count:,} -> {final_count:,} records")
        print(f"Removed {initial_count - final_count:,} invalid records")
        
        return df
    
    def engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create derived features from raw data.
        
        Args:
            df: DataFrame to process
            
        Returns:
            DataFrame with engineered features
        """
        df = df.copy()
        
        # Convert InvoiceDate to datetime
        df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'])
        
        # Create YearMonth for reporting
        df['InvoiceYearMonth'] = df['InvoiceDate'].apply(
            lambda date: 100 * date.year + date.month
        )
        
        # Calculate Revenue per transaction line
        df['Revenue'] = df['UnitPrice'] * df['Quantity']
        
        # Extract date components
        df['Year'] = df['InvoiceDate'].dt.year
        df['Month'] = df['InvoiceDate'].dt.month
        df['DayOfWeek'] = df['InvoiceDate'].dt.dayofweek
        df['Hour'] = df['InvoiceDate'].dt.hour
        
        print("Feature engineering completed")
        return df
    
    def filter_by_country(
        self, 
        df: pd.DataFrame, 
        country: Optional[str] = None
    ) -> pd.DataFrame:
        """
        Filter data for a specific country.
        
        Args:
            df: DataFrame to filter
            country: Target country. Uses config default if not provided.
            
        Returns:
            Filtered DataFrame
        """
        if country is None:
            country = config.TARGET_COUNTRY
            
        filtered_df = df[df['Country'] == country].reset_index(drop=True)
        print(f"Filtered to {country}: {len(filtered_df):,} records")
        
        return filtered_df
    
    def get_date_range_data(
        self, 
        df: pd.DataFrame, 
        start_date: str, 
        end_date: str
    ) -> pd.DataFrame:
        """
        Get data within a specific date range.
        
        Args:
            df: DataFrame to filter
            start_date: Start date (inclusive)
            end_date: End date (exclusive)
            
        Returns:
            Filtered DataFrame
        """
        start = pd.Timestamp(start_date)
        end = pd.Timestamp(end_date)
        
        filtered_df = df[
            (df['InvoiceDate'] >= start) & 
            (df['InvoiceDate'] < end)
        ].reset_index(drop=True)
        
        print(f"Date range {start_date} to {end_date}: {len(filtered_df):,} records")
        return filtered_df
    
    def run_preprocessing_pipeline(
        self, 
        country: Optional[str] = None
    ) -> pd.DataFrame:
        """
        Run the complete preprocessing pipeline.
        
        Args:
            country: Target country for filtering
            
        Returns:
            Fully processed DataFrame
        """
        print("\n" + "="*50)
        print("RUNNING DATA PREPROCESSING PIPELINE")
        print("="*50 + "\n")
        
        # Step 1: Load data
        self.load_data()
        
        # Step 2: Clean data
        cleaned_df = self.clean_data()
        
        # Step 3: Engineer features
        featured_df = self.engineer_features(cleaned_df)
        
        # Step 4: Filter by country
        self.processed_data = self.filter_by_country(featured_df, country)
        
        print("\nPreprocessing pipeline completed!")
        print(f"Final dataset shape: {self.processed_data.shape}")
        
        return self.processed_data
    
    def get_data_summary(self, df: Optional[pd.DataFrame] = None) -> dict:
        """
        Get a summary of the dataset.
        
        Args:
            df: DataFrame to summarize
            
        Returns:
            Dictionary with summary statistics
        """
        if df is None:
            df = self.processed_data
            
        summary = {
            'total_records': len(df),
            'unique_customers': df['CustomerID'].nunique(),
            'unique_products': df['StockCode'].nunique(),
            'unique_invoices': df['InvoiceNo'].nunique(),
            'date_range': (
                df['InvoiceDate'].min().strftime('%Y-%m-%d'),
                df['InvoiceDate'].max().strftime('%Y-%m-%d')
            ),
            'total_revenue': df['Revenue'].sum(),
            'countries': df['Country'].unique().tolist() if 'Country' in df.columns else None
        }
        
        return summary


if __name__ == "__main__":
    # Test the preprocessing module
    preprocessor = DataPreprocessor("customer_segmentation.csv")
    processed_data = preprocessor.run_preprocessing_pipeline()
    
    summary = preprocessor.get_data_summary()
    print("\nData Summary:")
    for key, value in summary.items():
        print(f"  {key}: {value}")

