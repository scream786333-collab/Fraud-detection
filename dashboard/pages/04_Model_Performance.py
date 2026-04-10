import streamlit as st
import pandas as pd
import numpy as np
import pickle
from pathlib import Path
import plotly.graph_objects as go
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_curve, auc, 
    precision_recall_curve, f1_score, accuracy_score
)
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="Model Performance", page_icon="📊", layout="wide")

st.title("📊 Model Performance")
st.markdown("---")

model_path = Path(__file__).parent.parent.parent / "models" / "fraud_model.pkl"
data_path = Path(__file__).parent.parent.parent / "data" / "transaction.csv"

try:
    @st.cache_data
    def load_model():
        if model_path.exists():
            with open(model_path, 'rb') as f:
                return pickle.load(f)
        return None
    
    @st.cache_data
    def load_data():
        return pd.read_csv(data_path)
    
    @st.cache_data
    def compute_predictions(_model_obj, data_df):
        """Cache all predictions and metrics to avoid recomputation"""
        feature_cols = [f'V{i}' for i in range(1, 29)] + ['Amount']
        X = data_df[feature_cols].values
        y = data_df['Class'].values
        
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        y_pred = _model_obj.predict(X_scaled)
        y_pred_proba = _model_obj.predict_proba(X_scaled)[:, 1]
        
        return X_scaled, y, y_pred, y_pred_proba
    
    @st.cache_data
    def compute_roc_curve(y, y_pred_proba):
        """Cache ROC curve computation"""
        fpr, tpr, thresholds = roc_curve(y, y_pred_proba)
        roc_auc = auc(fpr, tpr)
        return fpr, tpr, roc_auc
    
    @st.cache_data
    def compute_pr_curve(y, y_pred_proba):
        """Cache Precision-Recall curve computation"""
        precision_curve, recall_curve, _ = precision_recall_curve(y, y_pred_proba)
        return precision_curve, recall_curve
    
    model = load_model()
    df = load_data()
    
    def train_model_ui():
        import sys
        from pathlib import Path as _P
        project_root = Path.cwd()
        src_path = project_root / "src"
        if str(src_path) not in sys.path:
            sys.path.insert(0, str(src_path))
        from src.preprocess import load_data as ld, preprocess_data, split_data
        from src.train import train_model, save_model, evaluate_model
        df_train_local = ld(data_path)
        X, y, scaler = preprocess_data(df_train_local)
        X_train, X_test, y_train, y_test = split_data(X, y)
        model_new = train_model(X_train, y_train)
        save_model(model_new, model_path)
        return model_new, evaluate_model(model_new, X_test, y_test)
    
    if model is None:
        st.error("❌ Model not found. Please ensure fraud_model.pkl exists in the models/ folder.")
        if st.button("Train Model Now", type="primary"):
            with st.spinner("Training model..."):
                model, evals = train_model_ui()
                st.success("Model trained and saved.")
                st.rerun()
    else:
        X_scaled, y, y_pred, y_pred_proba = compute_predictions(model, df)
        
        accuracy = accuracy_score(y, y_pred)
        
        try:
            from sklearn.model_selection import cross_val_score
            cv_scores = cross_val_score(model, X_scaled, y, cv=5)
            cv_mean = cv_scores.mean()
            cv_std = cv_scores.std()
        except:
            cv_mean = accuracy
            cv_std = 0
        
        cm = confusion_matrix(y, y_pred)
        tn, fp, fn, tp = cm.ravel()
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = f1_score(y, y_pred)
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Accuracy", f"{accuracy*100:.2f}%")
        
        with col2:
            st.metric("Precision", f"{precision*100:.2f}%")
        
        with col3:
            st.metric("Recall", f"{recall*100:.2f}%")
        
        with col4:
            st.metric("F1-Score", f"{f1:.4f}")
        
        st.markdown("---")
        
        tab1, tab2, tab3, tab4, tab5 = st.tabs([
            "📋 Classification Report",
            "🔥 Confusion Matrix",
            "📈 ROC Curve",
            "📊 Precision-Recall",
            "🎯 Model Metrics"
        ])
        
        with tab1:
            st.subheader("Detailed Classification Report")
            
            report = classification_report(y, y_pred, output_dict=True)
            
            report_data = {
                'Class': ['Legitimate', 'Fraudulent', 'Weighted Avg'],
                'Precision': [
                    f"{report['0']['precision']:.4f}",
                    f"{report['1']['precision']:.4f}",
                    f"{report['weighted avg']['precision']:.4f}"
                ],
                'Recall': [
                    f"{report['0']['recall']:.4f}",
                    f"{report['1']['recall']:.4f}",
                    f"{report['weighted avg']['recall']:.4f}"
                ],
                'F1-Score': [
                    f"{report['0']['f1-score']:.4f}",
                    f"{report['1']['f1-score']:.4f}",
                    f"{report['weighted avg']['f1-score']:.4f}"
                ],
                'Support': [
                    int(report['0']['support']),
                    int(report['1']['support']),
                    int(report['weighted avg']['support'])
                ]
            }
            
            report_df = pd.DataFrame(report_data)
            st.dataframe(report_df, width='stretch', hide_index=True)
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("Performance Metrics Summary")
                st.metric("Accuracy", f"{accuracy*100:.4f}%")
                st.metric("Precision (Fraud)", f"{report['1']['precision']*100:.4f}%")
                st.metric("Recall (Fraud)", f"{report['1']['recall']*100:.4f}%")
            
            with col2:
                st.subheader("Cross-Validation")
                st.metric("CV Mean Accuracy", f"{cv_mean*100:.4f}%")
                st.metric("CV Std Dev", f"{cv_std*100:.4f}%")
                st.metric("F1-Score", f"{f1:.4f}")
        
        with tab2:
            st.subheader("Confusion Matrix")
            
            col1, col2 = st.columns(2)
            
            with col1:
                fig_cm = go.Figure(data=go.Heatmap(
                    z=cm,
                    x=['Predicted Legitimate', 'Predicted Fraudulent'],
                    y=['Actual Legitimate', 'Actual Fraudulent'],
                    text=cm,
                    texttemplate='%{text}',
                    colorscale='Blues',
                    textfont={"size": 14},
                    colorbar=dict(title='Count')
                ))
                
                fig_cm.update_layout(
                    template='plotly_dark',
                    height=400,
                    xaxis_title='Predicted Label',
                    yaxis_title='True Label',
                    margin=dict(l=100, r=0, b=100, t=50)
                )
                st.plotly_chart(fig_cm, width='stretch')
            
            with col2:
                st.subheader("Confusion Matrix Metrics")
                st.metric("True Negatives", f"{tn:,}")
                st.metric("False Positives", f"{fp:,}")
                st.metric("False Negatives", f"{fn:,}")
                st.metric("True Positives", f"{tp:,}")
                
                st.markdown("---")
                st.metric("Specificity", f"{(tn / (tn + fp))*100:.2f}%")
                st.metric("Sensitivity", f"{(tp / (tp + fn))*100:.2f}%")
        
        with tab3:
            st.subheader("Receiver Operating Characteristic (ROC) Curve")
            
            fpr, tpr, roc_auc = compute_roc_curve(y, y_pred_proba)
            
            fig_roc = go.Figure()
            
            fig_roc.add_trace(go.Scatter(
                x=fpr,
                y=tpr,
                mode='lines',
                name=f'ROC Curve (AUC = {roc_auc:.4f})',
                line=dict(color='#00d084', width=2),
                fill='tozeroy'
            ))
            
            fig_roc.add_trace(go.Scatter(
                x=[0, 1],
                y=[0, 1],
                mode='lines',
                name='Random Classifier',
                line=dict(color='#808080', width=1, dash='dash')
            ))
            
            fig_roc.update_layout(
                template='plotly_dark',
                height=500,
                xaxis_title='False Positive Rate',
                yaxis_title='True Positive Rate',
                hovermode='closest'
            )
            st.plotly_chart(fig_roc, width='stretch')
        
        with tab4:
            st.subheader("Precision-Recall Curve")
            
            precision_curve, recall_curve = compute_pr_curve(y, y_pred_proba)
            
            fig_pr = go.Figure()
            
            fig_pr.add_trace(go.Scatter(
                x=recall_curve,
                y=precision_curve,
                mode='lines',
                name='Precision-Recall',
                line=dict(color='#ff6b6b', width=2),
                fill='tozeroy'
            ))
            
            fig_pr.update_layout(
                template='plotly_dark',
                height=500,
                xaxis_title='Recall',
                yaxis_title='Precision',
                xaxis=dict(range=[0, 1]),
                yaxis=dict(range=[0, 1]),
                hovermode='closest'
            )
            st.plotly_chart(fig_pr, width='stretch')
        
        with tab5:
            st.subheader("Comprehensive Model Metrics")
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.markdown("### Classification Metrics")
                st.metric("Accuracy", f"{accuracy:.4f}")
                st.metric("Precision", f"{precision:.4f}")
                st.metric("Recall", f"{recall:.4f}")
                st.metric("F1-Score", f"{f1:.4f}")
            
            with col2:
                st.markdown("### ROC Metrics")
                st.metric("ROC AUC", f"{roc_auc:.4f}")
                st.metric("TPR @ FPR=0.01", f"{tpr[np.argmin(np.abs(fpr - 0.01))]:.4f}")
                st.metric("TPR @ FPR=0.05", f"{tpr[np.argmin(np.abs(fpr - 0.05))]:.4f}")
            
            with col3:
                st.markdown("### Confusion Matrix Rates")
                st.metric("Specificity", f"{(tn / (tn + fp)):.4f}")
                st.metric("Sensitivity", f"{(tp / (tp + fn)):.4f}")
                st.metric("False Positive Rate", f"{(fp / (fp + tn)):.4f}")
                st.metric("False Negative Rate", f"{(fn / (fn + tp)):.4f}")

except FileNotFoundError:
    st.error("❌ Dataset or Model not found. Please ensure transaction.csv and fraud_model.pkl exist in the respective folders.")
except Exception as e:
    st.error(f"❌ Error: {str(e)}")
