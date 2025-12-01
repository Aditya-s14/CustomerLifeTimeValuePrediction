"""
TEAM MEMBER 3: CLV Model Training Module
=========================================
Responsibilities:
- Prepare features for CLV prediction
- Calculate future revenue (target variable)
- Train XGBoost classification model
- Evaluate model performance
- Save and load trained models
"""

import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import xgboost as xgb
from typing import Optional, Tuple, Dict, Any
from pathlib import Path
import pickle
import sys

sys.path.append(str(Path(__file__).parent.parent))
from config import config


class CLVModel:
    """
    Customer Lifetime Value prediction using XGBoost classification.
    """
    
    def __init__(self):
        """Initialize the CLV Model."""
        self.model: Optional[xgb.XGBClassifier] = None
        self.ltv_kmeans: Optional[KMeans] = None
        self.feature_columns: list = []
        self.training_data: Optional[pd.DataFrame] = None
        
    def calculate_future_revenue(
        self, 
        transaction_df: pd.DataFrame,
        start_date: str = None,
        end_date: str = None
    ) -> pd.DataFrame:
        """
        Calculate future revenue for each customer within a date range.
        
        Args:
            transaction_df: Transaction DataFrame
            start_date: Start of future period
            end_date: End of future period
            
        Returns:
            DataFrame with CustomerID and future revenue
        """
        start_date = start_date or config.CLV_TARGET_START
        end_date = end_date or config.CLV_TARGET_END
        
        start = pd.Timestamp(start_date)
        end = pd.Timestamp(end_date)
        
        # Filter transactions to future period
        future_df = transaction_df[
            (transaction_df['InvoiceDate'] >= start) &
            (transaction_df['InvoiceDate'] < end)
        ].copy()
        
        # Ensure Revenue column exists
        if 'Revenue' not in future_df.columns:
            future_df['Revenue'] = future_df['UnitPrice'] * future_df['Quantity']
        
        # Aggregate by customer
        future_revenue = future_df.groupby('CustomerID')['Revenue'].sum().reset_index()
        future_revenue.columns = ['CustomerID', 'FutureRevenue']
        
        print(f"Future revenue calculated for {len(future_revenue):,} customers")
        print(f"  Period: {start_date} to {end_date}")
        print(f"  Total: ${future_revenue['FutureRevenue'].sum():,.2f}")
        
        return future_revenue
    
    def create_ltv_clusters(
        self, 
        df: pd.DataFrame, 
        revenue_column: str = 'FutureRevenue',
        n_clusters: int = None
    ) -> Tuple[pd.DataFrame, KMeans]:
        """
        Create LTV clusters based on future revenue.
        
        Args:
            df: DataFrame with future revenue
            revenue_column: Column name for revenue
            n_clusters: Number of LTV clusters
            
        Returns:
            Tuple of (DataFrame with LTV clusters, fitted KMeans)
        """
        n_clusters = n_clusters or config.LTV_CLUSTERS
        
        df = df.copy()
        
        self.ltv_kmeans = KMeans(n_clusters=n_clusters, random_state=42)
        df['LTVCluster'] = self.ltv_kmeans.fit_predict(df[[revenue_column]])
        
        # Order clusters so higher number = higher revenue
        cluster_means = df.groupby('LTVCluster')[revenue_column].mean().reset_index()
        cluster_means = cluster_means.sort_values(by=revenue_column).reset_index(drop=True)
        cluster_means['new_cluster'] = cluster_means.index
        
        mapping = dict(zip(cluster_means['LTVCluster'], cluster_means['new_cluster']))
        df['LTVCluster'] = df['LTVCluster'].map(mapping)
        
        print(f"\nLTV Clusters created ({n_clusters} clusters):")
        print(df.groupby('LTVCluster')[revenue_column].describe())
        
        return df, self.ltv_kmeans
    
    def prepare_training_data(
        self, 
        customer_df: pd.DataFrame, 
        transaction_df: pd.DataFrame,
        remove_outliers: bool = True
    ) -> pd.DataFrame:
        """
        Prepare complete training dataset by merging RFM features with LTV targets.
        
        Args:
            customer_df: Customer DataFrame with RFM features
            transaction_df: Transaction DataFrame for future revenue calculation
            remove_outliers: Whether to remove revenue outliers
            
        Returns:
            Training DataFrame with features and LTV target
        """
        print("\n" + "="*50)
        print("PREPARING TRAINING DATA")
        print("="*50)
        
        # Calculate future revenue
        future_revenue_df = self.calculate_future_revenue(transaction_df)
        
        # Merge with customer features
        training_df = customer_df.merge(future_revenue_df, on='CustomerID', how='left')
        training_df['FutureRevenue'] = training_df['FutureRevenue'].fillna(0)
        
        # Remove outliers if requested
        if remove_outliers:
            threshold = training_df['FutureRevenue'].quantile(config.REVENUE_QUANTILE_THRESHOLD)
            initial_count = len(training_df)
            training_df = training_df[training_df['FutureRevenue'] < threshold]
            print(f"Outliers removed: {initial_count - len(training_df)} customers")
        
        # Create LTV clusters
        training_df, _ = self.create_ltv_clusters(training_df)
        
        self.training_data = training_df
        return training_df
    
    def prepare_features(
        self, 
        df: pd.DataFrame, 
        target_column: str = 'LTVCluster',
        exclude_columns: list = None
    ) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Prepare feature matrix X and target vector y.
        
        Args:
            df: Training DataFrame
            target_column: Name of target column
            exclude_columns: Additional columns to exclude from features
            
        Returns:
            Tuple of (X features, y target)
        """
        exclude = ['CustomerID', target_column, 'FutureRevenue']
        if exclude_columns:
            exclude.extend(exclude_columns)
        
        # Convert categorical columns
        df_encoded = pd.get_dummies(df)
        
        # Remove excluded columns
        feature_cols = [col for col in df_encoded.columns if col not in exclude]
        self.feature_columns = feature_cols
        
        X = df_encoded[feature_cols]
        y = df[target_column]
        
        print(f"\nFeature matrix shape: {X.shape}")
        print(f"Target distribution:\n{y.value_counts().sort_index()}")
        
        return X, y
    
    def train_model(
        self, 
        X: pd.DataFrame, 
        y: pd.Series,
        test_size: float = None,
        max_depth: int = None,
        learning_rate: float = None
    ) -> Dict[str, Any]:
        """
        Train XGBoost classifier for LTV prediction.
        
        Args:
            X: Feature matrix
            y: Target vector
            test_size: Fraction for test set
            max_depth: XGBoost max_depth parameter
            learning_rate: XGBoost learning_rate parameter
            
        Returns:
            Dictionary with training results
        """
        test_size = test_size or config.TEST_SIZE
        max_depth = max_depth or config.XGB_MAX_DEPTH
        learning_rate = learning_rate or config.XGB_LEARNING_RATE
        
        print("\n" + "="*50)
        print("TRAINING CLV MODEL")
        print("="*50)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, 
            test_size=test_size, 
            random_state=config.RANDOM_STATE
        )
        
        print(f"\nTraining set: {len(X_train)} samples")
        print(f"Test set: {len(X_test)} samples")
        
        # Train model
        self.model = xgb.XGBClassifier(
            max_depth=max_depth,
            learning_rate=learning_rate,
            n_jobs=-1,
            random_state=config.RANDOM_STATE,
            use_label_encoder=False,
            eval_metric='mlogloss'
        )
        
        self.model.fit(X_train, y_train)
        
        # Evaluate
        train_accuracy = self.model.score(X_train, y_train)
        test_accuracy = self.model.score(X_test, y_test)
        y_pred = self.model.predict(X_test)
        
        print(f"\nTraining Accuracy: {train_accuracy:.4f}")
        print(f"Test Accuracy: {test_accuracy:.4f}")
        
        results = {
            'model': self.model,
            'train_accuracy': train_accuracy,
            'test_accuracy': test_accuracy,
            'y_test': y_test,
            'y_pred': y_pred,
            'X_train': X_train,
            'X_test': X_test,
            'feature_columns': self.feature_columns
        }
        
        return results
    
    def evaluate_model(self, y_true: pd.Series, y_pred: np.ndarray) -> Dict[str, Any]:
        """
        Generate comprehensive model evaluation metrics.
        
        Args:
            y_true: Actual labels
            y_pred: Predicted labels
            
        Returns:
            Dictionary with evaluation metrics
        """
        print("\n" + "="*50)
        print("MODEL EVALUATION")
        print("="*50)
        
        # Classification report
        report = classification_report(y_true, y_pred, output_dict=True)
        print("\nClassification Report:")
        print(classification_report(y_true, y_pred))
        
        # Confusion matrix
        cm = confusion_matrix(y_true, y_pred)
        print("\nConfusion Matrix:")
        print(cm)
        
        # Overall accuracy
        accuracy = accuracy_score(y_true, y_pred)
        
        evaluation = {
            'accuracy': accuracy,
            'classification_report': report,
            'confusion_matrix': cm
        }
        
        return evaluation
    
    def get_feature_importance(self) -> pd.DataFrame:
        """
        Get feature importance from trained model.
        
        Returns:
            DataFrame with feature importance scores
        """
        if self.model is None:
            raise ValueError("Model not trained yet!")
            
        importance = pd.DataFrame({
            'feature': self.feature_columns,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        return importance
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Make predictions on new data.
        
        Args:
            X: Feature matrix
            
        Returns:
            Array of predicted LTV clusters
        """
        if self.model is None:
            raise ValueError("Model not trained yet!")
            
        # Ensure feature columns match
        X = X[self.feature_columns]
        return self.model.predict(X)
    
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """
        Get prediction probabilities.
        
        Args:
            X: Feature matrix
            
        Returns:
            Array of prediction probabilities
        """
        if self.model is None:
            raise ValueError("Model not trained yet!")
            
        X = X[self.feature_columns]
        return self.model.predict_proba(X)
    
    def save_model(self, filepath: str = None):
        """
        Save trained model to disk.
        
        Args:
            filepath: Path to save the model
        """
        if filepath is None:
            filepath = config.MODELS_DIR / "clv_model.pkl"
        
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        
        model_data = {
            'model': self.model,
            'ltv_kmeans': self.ltv_kmeans,
            'feature_columns': self.feature_columns
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
            
        print(f"Model saved to: {filepath}")
    
    def load_model(self, filepath: str = None):
        """
        Load trained model from disk.
        
        Args:
            filepath: Path to load the model from
        """
        if filepath is None:
            filepath = config.MODELS_DIR / "clv_model.pkl"
            
        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)
            
        self.model = model_data['model']
        self.ltv_kmeans = model_data['ltv_kmeans']
        self.feature_columns = model_data['feature_columns']
        
        print(f"Model loaded from: {filepath}")
    
    def run_training_pipeline(
        self, 
        customer_df: pd.DataFrame, 
        transaction_df: pd.DataFrame
    ) -> Dict[str, Any]:
        """
        Run the complete CLV model training pipeline.
        
        Args:
            customer_df: Customer DataFrame with RFM features
            transaction_df: Transaction DataFrame
            
        Returns:
            Dictionary with all training results
        """
        print("\n" + "="*50)
        print("RUNNING CLV MODEL TRAINING PIPELINE")
        print("="*50 + "\n")
        
        # Step 1: Prepare training data
        training_df = self.prepare_training_data(customer_df, transaction_df)
        
        # Step 2: Prepare features
        X, y = self.prepare_features(training_df)
        
        # Step 3: Train model
        results = self.train_model(X, y)
        
        # Step 4: Evaluate model
        evaluation = self.evaluate_model(results['y_test'], results['y_pred'])
        results['evaluation'] = evaluation
        
        # Step 5: Get feature importance
        importance = self.get_feature_importance()
        results['feature_importance'] = importance
        
        print("\n" + "="*50)
        print("CLV MODEL TRAINING COMPLETE")
        print("="*50)
        
        return results


if __name__ == "__main__":
    # Test the CLV model module
    from data_preprocessing import DataPreprocessor
    from rfm_analysis import RFMAnalyzer
    
    # Preprocess data
    preprocessor = DataPreprocessor("customer_segmentation.csv")
    transaction_data = preprocessor.run_preprocessing_pipeline()
    
    # Run RFM analysis
    rfm_analyzer = RFMAnalyzer()
    customer_data = rfm_analyzer.run_rfm_pipeline(transaction_data)
    
    # Train CLV model
    clv_model = CLVModel()
    results = clv_model.run_training_pipeline(customer_data, transaction_data)
    
    print("\nFeature Importance:")
    print(results['feature_importance'].head(10))

