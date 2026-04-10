import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

def load_data(filepath):
    """Load creditcard dataset"""
    return pd.read_csv(filepath)

def get_feature_columns():
    """Get list of feature columns"""
    return [f'V{i}' for i in range(1, 29)] + ['Amount']

def preprocess_data(df):
    """Preprocess the dataset"""
    X = df[get_feature_columns()].copy()
    y = df['Class'].copy()
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_scaled = pd.DataFrame(X_scaled, columns=X.columns)
    
    return X_scaled, y, scaler

def split_data(X, y, test_size=0.3, random_state=42):
    """Split data into train and test sets"""
    return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)
