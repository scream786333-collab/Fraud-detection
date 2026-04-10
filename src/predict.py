import pickle
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

def load_model(filepath):
    """Load trained model"""
    with open(filepath, 'rb') as f:
        return pickle.load(f)

def predict_single(model, features, scaler=None):
    """Predict for a single sample"""
    features_array = np.array(features).reshape(1, -1)
    
    if scaler:
        features_array = scaler.transform(features_array)
    
    prediction = model.predict(features_array)[0]
    probability = model.predict_proba(features_array)[0][1]
    
    return prediction, probability

def predict_batch(model, features_df, scaler=None):
    """Predict for multiple samples"""
    if scaler:
        features_scaled = scaler.transform(features_df)
    else:
        features_scaled = features_df.values
    
    predictions = model.predict(features_scaled)
    probabilities = model.predict_proba(features_scaled)[:, 1]
    
    return predictions, probabilities
