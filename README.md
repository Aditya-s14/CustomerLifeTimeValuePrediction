# Customer Lifetime Value (CLV) Prediction Project

A machine learning project for predicting customer lifetime value using RFM (Recency, Frequency, Monetary) analysis and XGBoost classification.

## 🚀 Quick Start - Launch Dashboard

```bash
# Activate virtual environment
source venv/bin/activate

# Run the Streamlit dashboard
streamlit run app.py
```

Then open **http://localhost:8501** in your browser!

## Project Overview

This project analyzes e-commerce transaction data to:
1. Segment customers based on their purchasing behavior (RFM Analysis)
2. Predict Customer Lifetime Value using machine learning
3. Enable targeted marketing strategies for different customer segments
4. **Interactive Dashboard** for exploring data and making predictions

## Team Structure & Responsibilities

### 👤 Team Member 1: Data Engineering
**Module:** `src/data_preprocessing.py`

**Responsibilities:**
- Loading raw transaction data from CSV
- Data cleaning and validation (handling missing values, invalid entries)
- Feature engineering (date conversions, derived columns)
- Filtering data by country
- Data quality checks

**Key Functions:**
- `load_data()` - Load CSV data
- `clean_data()` - Remove invalid records
- `engineer_features()` - Create derived features
- `filter_by_country()` - Filter for target country
- `run_preprocessing_pipeline()` - Complete preprocessing workflow

---

### 👤 Team Member 2: RFM Analysis & Clustering
**Module:** `src/rfm_analysis.py`

**Responsibilities:**
- Calculate Recency, Frequency, Monetary metrics per customer
- Implement K-means clustering for each RFM component
- Determine optimal cluster numbers using Elbow Method
- Create customer segments (Low/Mid/High Value)
- Order clusters for consistent interpretation

**Key Functions:**
- `calculate_recency()` - Days since last purchase
- `calculate_frequency()` - Number of transactions
- `calculate_monetary()` - Total revenue generated
- `apply_rfm_clustering()` - K-means on all RFM metrics
- `assign_segments()` - Categorize customers into value segments

---

### 👤 Team Member 3: Machine Learning Model
**Module:** `src/clv_model.py`

**Responsibilities:**
- Prepare training data with feature/target split
- Calculate future revenue (target variable)
- Train XGBoost classification model
- Evaluate model performance (accuracy, precision, recall)
- Save and load trained models
- Feature importance analysis

**Key Functions:**
- `calculate_future_revenue()` - Compute future period revenue
- `create_ltv_clusters()` - Cluster customers by LTV
- `prepare_features()` - Create feature matrix X and target y
- `train_model()` - Train XGBoost classifier
- `evaluate_model()` - Generate performance metrics

---

### 👤 Team Member 4: Visualization & EDA
**Module:** `src/visualization.py`

**Responsibilities:**
- Exploratory Data Analysis visualizations
- RFM distribution and cluster plots
- Elbow method visualizations
- Customer segment analysis charts
- Model performance visualizations
- Interactive Plotly charts

**Key Functions:**
- `plot_rfm_distributions()` - Histograms of RFM metrics
- `plot_segment_distribution()` - Customer segment charts
- `plot_confusion_matrix()` - Model evaluation heatmap
- `plot_feature_importance()` - Feature importance bar chart
- `run_eda_pipeline()` - Complete EDA workflow

---

## Project Structure

```
machine_learning_project/
├── config/
│   ├── __init__.py
│   └── config.py              # Configuration settings
├── src/
│   ├── __init__.py
│   ├── data_preprocessing.py  # Team Member 1
│   ├── rfm_analysis.py        # Team Member 2
│   ├── clv_model.py           # Team Member 3
│   └── visualization.py       # Team Member 4
├── data/
│   └── customer_segmentation.csv
├── models/
│   └── clv_model.pkl          # Saved trained model
├── output/
│   └── (generated outputs)
├── main.py                    # Main pipeline script
├── requirements.txt           # Dependencies
└── README.md
```

## Installation

1. **Clone the repository:**
```bash
git clone <repository-url>
cd machine_learning_project
```

2. **Create virtual environment (Python 3.10.x):**
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies:**
```bash
pip install -r requirements.txt
```

## Usage

### Run Complete Pipeline
```bash
python main.py
```

### Skip Visualizations (faster)
```bash
python main.py --skip-viz
```

### Specify Custom Data Path
```bash
python main.py --data path/to/your/data.csv
```

### Run Individual Modules

**Data Preprocessing:**
```python
from src.data_preprocessing import DataPreprocessor

preprocessor = DataPreprocessor("customer_segmentation.csv")
data = preprocessor.run_preprocessing_pipeline()
```

**RFM Analysis:**
```python
from src.rfm_analysis import RFMAnalyzer

analyzer = RFMAnalyzer()
customer_data = analyzer.run_rfm_pipeline(transaction_data)
```

**CLV Model Training:**
```python
from src.clv_model import CLVModel

model = CLVModel()
results = model.run_training_pipeline(customer_data, transaction_data)
```

**Visualization:**
```python
from src.visualization import Visualizer

viz = Visualizer()
viz.plot_segment_distribution(customer_data)
```

## Dataset

The project uses the **Online Retail Dataset** containing transactions from a UK-based online retailer:

| Column | Description |
|--------|-------------|
| InvoiceNo | Invoice number |
| StockCode | Product code |
| Description | Product name |
| Quantity | Units purchased |
| InvoiceDate | Transaction date/time |
| UnitPrice | Price per unit |
| CustomerID | Customer identifier |
| Country | Customer's country |

## Model Performance

The XGBoost classifier achieves:
- **Training Accuracy:** ~96%
- **Test Accuracy:** ~90%

| LTV Cluster | Precision | Recall | F1-Score |
|-------------|-----------|--------|----------|
| Cluster 0 (Low LTV) | 0.98 | 0.93 | 0.95 |
| Cluster 1 (Mid LTV) | 0.67 | 0.85 | 0.75 |
| Cluster 2 (High LTV) | 0.60 | 0.50 | 0.55 |

## Configuration

All configurable parameters are in `config/config.py`:

```python
# Clustering Settings
RECENCY_CLUSTERS = 4
FREQUENCY_CLUSTERS = 4
REVENUE_CLUSTERS = 4
LTV_CLUSTERS = 3

# Model Settings
TEST_SIZE = 0.05
XGB_MAX_DEPTH = 5
XGB_LEARNING_RATE = 0.1
```

## Git Workflow for Team

1. Each team member works on their own branch:
   - `feature/data-preprocessing`
   - `feature/rfm-analysis`
   - `feature/clv-model`
   - `feature/visualization`

2. Create Pull Requests to merge into `main`

3. Code review by at least one other team member

4. Keep `main` branch stable and deployable

## License

This project is for educational purposes.

