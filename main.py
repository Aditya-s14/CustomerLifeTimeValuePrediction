"""
CLV Prediction Project - Main Pipeline
=======================================

This script orchestrates the complete Customer Lifetime Value prediction pipeline.
It integrates work from all 4 team members:
    - Team Member 1: Data Preprocessing
    - Team Member 2: RFM Analysis
    - Team Member 3: CLV Model Training
    - Team Member 4: Visualization

Usage:
    python main.py
    python main.py --skip-viz  # Skip visualizations for faster execution
"""

import argparse
from pathlib import Path
import sys

# Add project root to path
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import config
from src.data_preprocessing import DataPreprocessor
from src.rfm_analysis import RFMAnalyzer
from src.clv_model import CLVModel
from src.visualization import Visualizer


def create_directories():
    """Create necessary project directories."""
    directories = [
        config.DATA_DIR,
        config.OUTPUT_DIR,
        config.MODELS_DIR
    ]
    
    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)
        print(f"Directory ready: {directory}")


def run_pipeline(
    data_path: str = None,
    skip_viz: bool = False,
    save_model: bool = True
):
    """
    Run the complete CLV prediction pipeline.
    
    Args:
        data_path: Path to the input CSV file
        skip_viz: Skip visualization steps
        save_model: Save trained model to disk
    """
    print("\n" + "="*60)
    print("   CUSTOMER LIFETIME VALUE PREDICTION PIPELINE")
    print("="*60 + "\n")
    
    # Setup
    create_directories()
    
    # =========================================================
    # STEP 1: DATA PREPROCESSING (Team Member 1)
    # =========================================================
    print("\n" + "-"*60)
    print("STEP 1: DATA PREPROCESSING")
    print("-"*60)
    
    preprocessor = DataPreprocessor(data_path)
    transaction_data = preprocessor.run_preprocessing_pipeline()
    
    # Print summary
    summary = preprocessor.get_data_summary()
    print("\nData Summary:")
    for key, value in summary.items():
        print(f"  {key}: {value}")
    
    # =========================================================
    # STEP 2: RFM ANALYSIS (Team Member 2)
    # =========================================================
    print("\n" + "-"*60)
    print("STEP 2: RFM ANALYSIS & CUSTOMER SEGMENTATION")
    print("-"*60)
    
    rfm_analyzer = RFMAnalyzer()
    customer_data = rfm_analyzer.run_rfm_pipeline(transaction_data)
    
    # Print segment summary
    segment_summary = rfm_analyzer.get_segment_summary()
    print("\nSegment Summary:")
    print(segment_summary)
    
    # =========================================================
    # STEP 3: CLV MODEL TRAINING (Team Member 3)
    # =========================================================
    print("\n" + "-"*60)
    print("STEP 3: CLV MODEL TRAINING")
    print("-"*60)
    
    clv_model = CLVModel()
    results = clv_model.run_training_pipeline(customer_data, transaction_data)
    
    # Print feature importance
    print("\nTop 10 Feature Importance:")
    print(results['feature_importance'].head(10))
    
    if save_model:
        clv_model.save_model()
    
    # =========================================================
    # STEP 4: VISUALIZATION & EDA (Team Member 4)
    # =========================================================
    if not skip_viz:
        print("\n" + "-"*60)
        print("STEP 4: VISUALIZATION & EDA")
        print("-"*60)
        
        visualizer = Visualizer()
        
        # RFM visualizations
        print("\nGenerating RFM visualizations...")
        visualizer.plot_rfm_distributions(customer_data)
        visualizer.plot_rfm_clusters(customer_data)
        visualizer.plot_segment_distribution(customer_data)
        
        # Model performance visualizations
        print("\nGenerating model performance visualizations...")
        visualizer.plot_confusion_matrix(
            results['evaluation']['confusion_matrix'],
            labels=[f'Cluster {i}' for i in range(config.LTV_CLUSTERS)]
        )
        visualizer.plot_feature_importance(results['feature_importance'])
        visualizer.plot_model_performance(results['evaluation']['classification_report'])
    
    # =========================================================
    # FINAL SUMMARY
    # =========================================================
    print("\n" + "="*60)
    print("   PIPELINE COMPLETE")
    print("="*60)
    
    print(f"""
    Results Summary:
    ----------------
    Total Customers Analyzed: {len(customer_data):,}
    
    Customer Segments:
    - High-Value: {(customer_data['Segment'] == 'High-Value').sum():,} customers
    - Mid-Value:  {(customer_data['Segment'] == 'Mid-Value').sum():,} customers
    - Low-Value:  {(customer_data['Segment'] == 'Low-Value').sum():,} customers
    
    Model Performance:
    - Training Accuracy: {results['train_accuracy']:.2%}
    - Test Accuracy:     {results['test_accuracy']:.2%}
    
    Model saved to: {config.MODELS_DIR / 'clv_model.pkl'}
    """)
    
    return {
        'preprocessor': preprocessor,
        'rfm_analyzer': rfm_analyzer,
        'clv_model': clv_model,
        'customer_data': customer_data,
        'transaction_data': transaction_data,
        'results': results
    }


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description='CLV Prediction Pipeline'
    )
    parser.add_argument(
        '--data', 
        type=str, 
        default='customer_segmentation.csv',
        help='Path to input CSV file'
    )
    parser.add_argument(
        '--skip-viz', 
        action='store_true',
        help='Skip visualization steps'
    )
    parser.add_argument(
        '--no-save', 
        action='store_true',
        help='Do not save the trained model'
    )
    
    args = parser.parse_args()
    
    run_pipeline(
        data_path=args.data,
        skip_viz=args.skip_viz,
        save_model=not args.no_save
    )


if __name__ == "__main__":
    main()

