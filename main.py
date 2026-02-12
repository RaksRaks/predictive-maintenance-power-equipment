"""
Main script for predictive maintenance.
"""

import pandas as pd
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from src.feature_engineering import prepare_features
from src.models import MaintenanceClassifier, identify_high_risk_equipment


def main():
    """Run the complete predictive maintenance pipeline."""
    
    print("="*60)
    print("Predictive Maintenance Pipeline")
    print("="*60)
    
    # Load data
    print("\n1. Loading data...")
    # Replace with your actual data file
    # df = pd.read_csv('data/sensor_data.csv')
    
    # For demonstration, create synthetic data
    np.random.seed(42)
    n_samples = 1000
    
    # Simulate sensor readings
    sensor_data = {
        'temperature': np.random.normal(75, 10, n_samples),
        'vibration': np.random.normal(0.5, 0.2, n_samples),
        'pressure': np.random.normal(100, 15, n_samples),
        'current': np.random.normal(50, 8, n_samples),
        'cycle': np.arange(n_samples)
    }
    
    # Create failure labels (10% failure rate)
    failure = np.random.choice([0, 1], size=n_samples, p=[0.9, 0.1])
    
    # Make failures correlate with sensor readings
    failure_mask = failure == 1
    sensor_data['temperature'][failure_mask] += 20
    sensor_data['vibration'][failure_mask] += 0.5
    
    df = pd.DataFrame(sensor_data)
    df['failure'] = failure
    
    print(f"Data shape: {df.shape}")
    print(f"Failure rate: {failure.mean()*100:.1f}%")
    
    # Feature engineering
    print("\n2. Engineering features...")
    sensor_columns = ['temperature', 'vibration', 'pressure', 'current']
    df = prepare_features(df, sensor_columns, target_column='failure')
    
    # Split data
    print("\n3. Splitting data...")
    train_size = int(0.7 * len(df))
    val_size = int(0.15 * len(df))
    
    train_df = df.iloc[:train_size]
    val_df = df.iloc[train_size:train_size+val_size]
    test_df = df.iloc[train_size+val_size:]
    
    print(f"Train set: {train_df.shape}")
    print(f"Validation set: {val_df.shape}")
    print(f"Test set: {test_df.shape}")
    
    # Prepare features and target
    feature_cols = [col for col in df.columns if col != 'failure']
    
    X_train = train_df[feature_cols]
    y_train = train_df['failure']
    X_val = val_df[feature_cols]
    y_val = val_df['failure']
    X_test = test_df[feature_cols]
    y_test = test_df['failure']
    
    # Train model
    print("\n4. Training classifier...")
    classifier = MaintenanceClassifier(model_type='random_forest', handle_imbalance=True)
    classifier.fit(X_train, y_train)
    
    # Validation predictions
    print("\n5. Evaluating on validation set...")
    val_predictions = classifier.predict(X_val)
    val_probabilities = classifier.predict_proba(X_val)
    
    print("\nValidation Classification Report:")
    print(classification_report(y_val, val_predictions, target_names=['Normal', 'Failure']))
    
    val_auc = roc_auc_score(y_val, val_probabilities[:, 1])
    print(f"Validation ROC-AUC: {val_auc:.4f}")
    
    # Test set evaluation
    print("\n6. Evaluating on test set...")
    test_predictions = classifier.predict(X_test)
    test_probabilities = classifier.predict_proba(X_test)
    
    print("\nTest Classification Report:")
    print(classification_report(y_test, test_predictions, target_names=['Normal', 'Failure']))
    
    test_auc = roc_auc_score(y_test, test_probabilities[:, 1])
    print(f"Test ROC-AUC: {test_auc:.4f}")
    
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, test_predictions))
    
    # Identify high-risk equipment
    print("\n7. Identifying high-risk equipment...")
    high_risk_indices, high_risk_probs = identify_high_risk_equipment(
        test_predictions, test_probabilities, threshold=0.7
    )
    
    print(f"\nHigh-risk equipment identified: {len(high_risk_indices)}")
    if len(high_risk_indices) > 0:
        print(f"Average failure probability: {high_risk_probs.mean():.2%}")
    
    # Feature importance
    print("\n8. Feature importance...")
    importance_df = classifier.get_feature_importance()
    if importance_df is not None:
        print("\nTop 10 most important features:")
        print(importance_df.head(10).to_string(index=False))
    
    # Save model
    print("\n9. Saving model...")
    import os
    os.makedirs('models', exist_ok=True)
    classifier.save('models/maintenance_classifier.pkl')
    
    print("\n" + "="*60)
    print("Pipeline complete!")
    print("="*60)


if __name__ == "__main__":
    main()
