# Predictive Maintenance for Power Equipment

A machine learning solution for predicting equipment failures based on sensor readings and operational data.

## Overview

This project implements classification models to predict equipment failures before they occur, enabling proactive maintenance scheduling and reducing unplanned downtime. The system analyzes sensor data patterns to identify equipment at high risk of failure.

## Problem Statement

Unplanned equipment failures in power systems lead to costly downtime, emergency repairs, and potential safety hazards. This project predicts equipment failures in advance by analyzing sensor readings, operational patterns, and degradation indicators.

## Key Features

- Binary classification for failure prediction
- Handling of imbalanced datasets using SMOTE
- Feature importance analysis for root cause identification
- Risk scoring for maintenance prioritization
- Multiple model comparison
- Production-ready prediction pipeline

## Technical Stack

- Python 3.8+
- Pandas, NumPy for data manipulation
- Scikit-learn for ML models
- Imbalanced-learn for SMOTE
- SHAP for model interpretability
- Matplotlib, Seaborn for visualization

## Project Structure

```
Predictive_Maintenance_Power_Equipment/
├── data/                   # Dataset storage
├── notebooks/              # Jupyter notebooks
├── src/                    # Source code
│   ├── data_processing.py
│   ├── feature_engineering.py
│   ├── models.py
│   └── evaluation.py
├── models/                 # Saved model files
├── results/                # Predictions and reports
├── requirements.txt
└── README.md
```

## Installation

```bash
pip install -r requirements.txt
```

## Usage

1. Place sensor data in the data/ folder
2. Run data preprocessing:
   ```bash
   python src/data_processing.py
   ```
3. Train classification models:
   ```bash
   python src/models.py
   ```
4. Generate predictions and risk scores:
   ```bash
   python src/evaluation.py
   ```

## Model Performance

Models are evaluated using:
- Precision, Recall, F1-Score
- ROC-AUC Score
- Confusion Matrix
- Feature Importance Rankings

## Results

The Random Forest classifier with SMOTE achieves strong performance in identifying high-risk equipment while maintaining low false positive rates. Feature importance analysis reveals key degradation indicators.

## Business Impact

Predictive maintenance enables:
- Reduced unplanned downtime
- Optimized maintenance scheduling
- Lower repair costs
- Extended equipment lifespan
- Improved safety and reliability

## Future Enhancements

- Real-time monitoring dashboard
- Multi-class failure type prediction
- Remaining useful life estimation
- Integration with maintenance management systems

## License

MIT License
