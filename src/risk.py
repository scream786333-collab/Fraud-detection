import numpy as np

def calculate_risk_score(probability, amount=None, frequency=None):
    """
    Calculate risk score based on model probability and transaction features
    Returns score between 0 and 100
    """
    base_score = probability * 100
    
    if amount is not None:
        amount_factor = min(amount / 1000, 1.0)
        base_score += amount_factor * 10
    
    risk_score = min(base_score, 100)
    return risk_score

def get_risk_level(risk_score):
    """Get risk level label"""
    if risk_score < 30:
        return "LOW"
    elif risk_score < 60:
        return "MEDIUM"
    elif risk_score < 80:
        return "HIGH"
    else:
        return "CRITICAL"

def get_risk_color(risk_score):
    """Get color based on risk score"""
    if risk_score < 30:
        return "#00d084"
    elif risk_score < 60:
        return "#ffa500"
    elif risk_score < 80:
        return "#ff6b6b"
    else:
        return "#8b0000"

def generate_risk_recommendation(risk_score, fraud_prob):
    """Generate recommendation based on risk"""
    if risk_score < 30:
        return "✓ Transaction appears safe. No action required."
    elif risk_score < 60:
        return "⚠ Review recommended. Transaction shows some irregular patterns."
    elif risk_score < 80:
        return "⛔ High risk detected. Manual verification recommended."
    else:
        return "🚨 Critical risk! Immediate action required. Block transaction."
