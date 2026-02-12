"""
Feature engineering for predictive maintenance.
"""

import pandas as pd
import numpy as np


def create_sensor_statistics(df, sensor_columns, windows=[5, 10, 20]):
    """
    Create statistical features from sensor readings.
    
    Args:
        df: Input DataFrame
        sensor_columns: List of sensor column names
        windows: List of rolling window sizes
        
    Returns:
        DataFrame with statistical features
    """
    df = df.copy()
    
    for col in sensor_columns:
        for window in windows:
            # Rolling statistics
            df[f'{col}_rolling_mean_{window}'] = df[col].rolling(
                window=window, min_periods=1
            ).mean()
            
            df[f'{col}_rolling_std_{window}'] = df[col].rolling(
                window=window, min_periods=1
            ).std()
            
            df[f'{col}_rolling_min_{window}'] = df[col].rolling(
                window=window, min_periods=1
            ).min()
            
            df[f'{col}_rolling_max_{window}'] = df[col].rolling(
                window=window, min_periods=1
            ).max()
    
    return df


def create_degradation_features(df, sensor_columns):
    """
    Create features that capture equipment degradation over time.
    
    Args:
        df: Input DataFrame
        sensor_columns: List of sensor column names
        
    Returns:
        DataFrame with degradation features
    """
    df = df.copy()
    
    for col in sensor_columns:
        # Rate of change
        df[f'{col}_rate_of_change'] = df[col].diff()
        
        # Cumulative deviation from baseline
        baseline = df[col].iloc[:100].mean()
        df[f'{col}_cumulative_deviation'] = (df[col] - baseline).cumsum()
        
        # Trend indicator
        df[f'{col}_trend'] = df[col].rolling(window=20, min_periods=1).apply(
            lambda x: np.polyfit(range(len(x)), x, 1)[0] if len(x) > 1 else 0
        )
    
    return df


def create_interaction_features(df, sensor_columns):
    """
    Create interaction features between sensors.
    
    Args:
        df: Input DataFrame
        sensor_columns: List of sensor column names
        
    Returns:
        DataFrame with interaction features
    """
    df = df.copy()
    
    # Create ratios between key sensors
    if len(sensor_columns) >= 2:
        for i in range(len(sensor_columns)):
            for j in range(i + 1, min(i + 3, len(sensor_columns))):
                col1, col2 = sensor_columns[i], sensor_columns[j]
                df[f'{col1}_{col2}_ratio'] = df[col1] / (df[col2] + 1e-6)
    
    return df


def create_operational_features(df):
    """
    Create features related to operational conditions.
    
    Args:
        df: Input DataFrame
        
    Returns:
        DataFrame with operational features
    """
    df = df.copy()
    
    # Operating cycles
    if 'cycle' in df.columns:
        df['cycle_squared'] = df['cycle'] ** 2
        df['cycle_log'] = np.log1p(df['cycle'])
    
    # Time-based features
    if 'timestamp' in df.columns or df.index.name == 'timestamp':
        if df.index.name != 'timestamp':
            df['hour'] = pd.to_datetime(df['timestamp']).dt.hour
        else:
            df['hour'] = df.index.hour
        
        df['is_peak_hour'] = ((df['hour'] >= 8) & (df['hour'] <= 18)).astype(int)
    
    return df


def prepare_features(df, sensor_columns, target_column='failure'):
    """
    Complete feature engineering pipeline.
    
    Args:
        df: Input DataFrame
        sensor_columns: List of sensor column names
        target_column: Name of the target variable
        
    Returns:
        DataFrame with all engineered features
    """
    print("Creating sensor statistics...")
    df = create_sensor_statistics(df, sensor_columns)
    
    print("Creating degradation features...")
    df = create_degradation_features(df, sensor_columns)
    
    print("Creating interaction features...")
    df = create_interaction_features(df, sensor_columns)
    
    print("Creating operational features...")
    df = create_operational_features(df)
    
    # Drop rows with NaN values
    df = df.dropna()
    
    print(f"Feature engineering complete. Shape: {df.shape}")
    
    return df


if __name__ == "__main__":
    print("Feature engineering module loaded successfully")
    print("Available functions:")
    print("  - create_sensor_statistics()")
    print("  - create_degradation_features()")
    print("  - create_interaction_features()")
    print("  - create_operational_features()")
    print("  - prepare_features()")
