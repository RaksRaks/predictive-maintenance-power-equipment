"""
Classification models for predictive maintenance.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
import joblib

try:
    from imblearn.over_sampling import SMOTE
    SMOTE_AVAILABLE = True
except ImportError:
    SMOTE_AVAILABLE = False
    print("Warning: imbalanced-learn not available. Using class weights instead.")


class MaintenanceClassifier:
    """Classifier for predicting equipment failures."""
    
    def __init__(self, model_type='random_forest', handle_imbalance=True):
        """
        Initialize the classifier.
        
        Args:
            model_type: Type of model ('logistic', 'random_forest')
            handle_imbalance: Whether to use SMOTE for class imbalance
        """
        self.model_type = model_type
        self.handle_imbalance = handle_imbalance
        self.model = None
        self.scaler = StandardScaler()
        self.smote = SMOTE(random_state=42) if (handle_imbalance and SMOTE_AVAILABLE) else None
        self.feature_names = None
        
        self._initialize_model()
    
    def _initialize_model(self):
        """Initialize the appropriate model."""
        if self.model_type == 'logistic':
            self.model = LogisticRegression(
                max_iter=1000,
                class_weight='balanced',
                random_state=42
            )
        elif self.model_type == 'random_forest':
            self.model = RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                min_samples_split=10,
                min_samples_leaf=5,
                class_weight='balanced',
                random_state=42,
                n_jobs=-1
            )
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")
    
    def fit(self, X_train, y_train):
        """
        Train the model.
        
        Args:
            X_train: Training features
            y_train: Training labels
        """
        self.feature_names = X_train.columns.tolist()
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        
        # Handle class imbalance with SMOTE
        if self.handle_imbalance and self.smote and SMOTE_AVAILABLE:
            print("Applying SMOTE to handle class imbalance...")
            X_train_scaled, y_train = self.smote.fit_resample(X_train_scaled, y_train)
            print(f"After SMOTE - Class distribution: {np.bincount(y_train)}")
        elif self.handle_imbalance:
            print("Using class weights to handle imbalance (SMOTE not available)")
        
        # Train model
        print(f"Training {self.model_type} model...")
        self.model.fit(X_train_scaled, y_train)
        print("Training complete")
    
    def predict(self, X):
        """
        Make predictions.
        
        Args:
            X: Features for prediction
            
        Returns:
            Array of predicted classes
        """
        X_scaled = self.scaler.transform(X)
        predictions = self.model.predict(X_scaled)
        return predictions
    
    def predict_proba(self, X):
        """
        Get prediction probabilities.
        
        Args:
            X: Features for prediction
            
        Returns:
            Array of class probabilities
        """
        X_scaled = self.scaler.transform(X)
        probabilities = self.model.predict_proba(X_scaled)
        return probabilities
    
    def get_feature_importance(self):
        """
        Get feature importance scores.
        
        Returns:
            DataFrame with feature names and importance scores
        """
        if hasattr(self.model, 'feature_importances_'):
            importance_df = pd.DataFrame({
                'feature': self.feature_names,
                'importance': self.model.feature_importances_
            })
            importance_df = importance_df.sort_values('importance', ascending=False)
            return importance_df
        elif hasattr(self.model, 'coef_'):
            importance_df = pd.DataFrame({
                'feature': self.feature_names,
                'importance': np.abs(self.model.coef_[0])
            })
            importance_df = importance_df.sort_values('importance', ascending=False)
            return importance_df
        else:
            print("Feature importance not available")
            return None
    
    def save(self, filepath):
        """Save the model to disk."""
        model_data = {
            'model': self.model,
            'scaler': self.scaler,
            'feature_names': self.feature_names,
            'model_type': self.model_type,
            'handle_imbalance': self.handle_imbalance
        }
        joblib.dump(model_data, filepath)
        print(f"Model saved to {filepath}")
    
    @classmethod
    def load(cls, filepath):
        """Load a saved model from disk."""
        model_data = joblib.load(filepath)
        classifier = cls(
            model_type=model_data['model_type'],
            handle_imbalance=model_data['handle_imbalance']
        )
        classifier.model = model_data['model']
        classifier.scaler = model_data['scaler']
        classifier.feature_names = model_data['feature_names']
        print(f"Model loaded from {filepath}")
        return classifier


def identify_high_risk_equipment(predictions, probabilities, threshold=0.7):
    """
    Identify equipment at high risk of failure.
    
    Args:
        predictions: Predicted classes
        probabilities: Prediction probabilities
        threshold: Probability threshold for high risk
        
    Returns:
        Array of high-risk indices
    """
    failure_probs = probabilities[:, 1]
    high_risk_mask = failure_probs >= threshold
    high_risk_indices = np.where(high_risk_mask)[0]
    
    return high_risk_indices, failure_probs[high_risk_mask]


if __name__ == "__main__":
    print("Models module loaded successfully")
    print("Available classes:")
    print("  - MaintenanceClassifier")
    print("\nAvailable functions:")
    print("  - identify_high_risk_equipment()")
