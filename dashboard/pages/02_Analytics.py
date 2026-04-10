import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from pathlib import Path
import pickle

st.set_page_config(page_title="Analytics", page_icon="📈", layout="wide")

st.title("📈 Analytics")
st.markdown("---")

data_path = Path(__file__).parent.parent.parent / "data" / "transaction.csv"
model_path = Path(__file__).parent.parent.parent / "models" / "fraud_model.pkl"

try:
    @st.cache_data
    def load_data():
        return pd.read_csv(data_path)
    
    df = load_data()
    
    @st.cache_data
    def load_model():
        if model_path.exists():
            with open(model_path, 'rb') as f:
                return pickle.load(f)
        return None
    
    model = load_model()
    
    # training helper
    def train_model_ui():
        import sys
        from pathlib import Path as _P
        project_root = Path.cwd()
        src_path = project_root / "src"
        if str(src_path) not in sys.path:
            sys.path.insert(0, str(src_path))
        from src.preprocess import load_data, preprocess_data, split_data
        from src.train import train_model, save_model, evaluate_model
        df_train = load_data(data_path)
        X, y, scaler = preprocess_data(df_train)
        X_train, X_test, y_train, y_test = split_data(X, y)
        model_new = train_model(X_train, y_train)
        save_model(model_new, model_path)
        return model_new, evaluate_model(model_new, X_test, y_test)
    
    if model is None:
        st.warning("Model file not found.")
        if st.button("Train Model Now", type="primary"):
            with st.spinner("Training model..."):
                model, evals = train_model_ui()
                st.success("Model trained and saved.")
                st.rerun()
        st.stop()
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Feature Importance")
        if model and hasattr(model, 'feature_importances_'):
            feature_names = [f'V{i}' for i in range(1, 29)] + ['Amount']
            importances = model.feature_importances_
            
            indices = np.argsort(importances)[::-1][:15]
            top_features = [feature_names[i] for i in indices]
            top_importances = importances[indices]
            
            fig_importance = go.Figure(data=[
                go.Bar(
                    x=top_importances,
                    y=top_features,
                    orientation='h',
                    marker=dict(
                        color=top_importances,
                        colorscale='Viridis',
                        showscale=False
                    )
                )
            ])
            fig_importance.update_layout(
                template='plotly_dark',
                height=500,
                xaxis_title='Importance Score',
                yaxis_title='Features',
                showlegend=False,
                margin=dict(l=0, r=0, t=0, b=0)
            )
            st.plotly_chart(fig_importance, width='stretch')
        else:
            st.warning("Model not loaded. Cannot display feature importance.")
    
    with col2:
        st.subheader("Feature Statistics")
        st.metric("Total Features", "29")
        st.metric("Numeric Features", "29")
        
        with st.expander("Feature List"):
            features = [f'V{i}' for i in range(1, 29)] + ['Amount']
            for i, feat in enumerate(features, 1):
                st.write(f"{i}. {feat}")
    
    st.markdown("---")
    
    tab1, tab2, tab3 = st.tabs(["🔥 Correlation Heatmap", "📊 Fraud Analysis", "🎯 Feature Patterns"])
    
    with tab1:
        st.subheader("Feature Correlation Matrix")
        
        feature_cols = [f'V{i}' for i in range(1, 29)] + ['Amount', 'Class']
        df_corr = df[feature_cols].copy()
        
        with st.spinner("Computing correlation matrix..."):
            corr_matrix = df_corr.corr()
        
        fig_heatmap = go.Figure(data=go.Heatmap(
            z=corr_matrix.values,
            x=corr_matrix.columns,
            y=corr_matrix.columns,
            colorscale='RdBu',
            zmid=0,
            zmin=-1,
            zmax=1,
            colorbar=dict(title='Correlation')
        ))
        
        fig_heatmap.update_layout(
            template='plotly_dark',
            height=800,
            width=1000,
        )
        st.plotly_chart(fig_heatmap, width='stretch')
    
    with tab2:
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Fraud Distribution by Amount Quartiles")
            
            df['Amount_Quartile'] = pd.qcut(df['Amount'], q=4, labels=['Q1', 'Q2', 'Q3', 'Q4'])
            fraud_by_quartile = df.groupby('Amount_Quartile')['Class'].agg(['sum', 'count'])
            fraud_by_quartile['fraud_rate'] = (fraud_by_quartile['sum'] / fraud_by_quartile['count'] * 100)
            
            fig_quartile = go.Figure(data=[
                go.Bar(
                    x=fraud_by_quartile.index,
                    y=fraud_by_quartile['fraud_rate'],
                    marker=dict(color=fraud_by_quartile['fraud_rate'], colorscale='Reds'),
                    text=fraud_by_quartile['fraud_rate'].round(2),
                    textposition='outside'
                )
            ])
            fig_quartile.update_layout(
                template='plotly_dark',
                height=400,
                xaxis_title='Amount Quartile',
                yaxis_title='Fraud Rate (%)',
                showlegend=False
            )
            st.plotly_chart(fig_quartile, width='stretch')
        
        with col2:
            st.subheader("Class Distribution Statistics")
            
            class_stats = {
                'Class': ['Legitimate', 'Fraudulent'],
                'Count': [(df['Class'] == 0).sum(), (df['Class'] == 1).sum()],
                'Percentage': [
                    f"{(df['Class'] == 0).sum() / len(df) * 100:.2f}%",
                    f"{(df['Class'] == 1).sum() / len(df) * 100:.2f}%"
                ],
                'Avg Amount': [
                    f"${df[df['Class'] == 0]['Amount'].mean():.2f}",
                    f"${df[df['Class'] == 1]['Amount'].mean():.2f}"
                ]
            }
            stats_df = pd.DataFrame(class_stats)
            st.dataframe(stats_df, width='stretch', hide_index=True)
    
    with tab3:
        st.subheader("Feature Patterns - Amount vs V1")
        
        fig_scatter = go.Figure()
        
        legitimate = df[df['Class'] == 0].sample(n=min(1000, len(df[df['Class'] == 0])))
        fraudulent = df[df['Class'] == 1].sample(n=min(500, len(df[df['Class'] == 1])))
        
        fig_scatter.add_trace(go.Scatter(
            x=legitimate['V1'],
            y=legitimate['Amount'],
            mode='markers',
            name='Legitimate',
            marker=dict(color='#00d084', size=5, opacity=0.6),
            hovertemplate='V1: %{x:.2f}<br>Amount: $%{y:.2f}<extra></extra>'
        ))
        
        fig_scatter.add_trace(go.Scatter(
            x=fraudulent['V1'],
            y=fraudulent['Amount'],
            mode='markers',
            name='Fraudulent',
            marker=dict(color='#ff6b6b', size=6, opacity=0.8),
            hovertemplate='V1: %{x:.2f}<br>Amount: $%{y:.2f}<extra></extra>'
        ))
        
        fig_scatter.update_layout(
            template='plotly_dark',
            height=500,
            xaxis_title='Feature V1 (Scaled)',
            yaxis_title='Amount ($)',
            hovermode='closest'
        )
        st.plotly_chart(fig_scatter, width='stretch')
        
        st.subheader("Feature Patterns - V2 vs V3")
        
        fig_scatter2 = go.Figure()
        
        fig_scatter2.add_trace(go.Scatter(
            x=legitimate['V2'],
            y=legitimate['V3'],
            mode='markers',
            name='Legitimate',
            marker=dict(color='#00d084', size=5, opacity=0.6),
            hovertemplate='V2: %{x:.2f}<br>V3: %{y:.2f}<extra></extra>'
        ))
        
        fig_scatter2.add_trace(go.Scatter(
            x=fraudulent['V2'],
            y=fraudulent['V3'],
            mode='markers',
            name='Fraudulent',
            marker=dict(color='#ff6b6b', size=6, opacity=0.8),
            hovertemplate='V2: %{x:.2f}<br>V3: %{y:.2f}<extra></extra>'
        ))
        
        fig_scatter2.update_layout(
            template='plotly_dark',
            height=500,
            xaxis_title='Feature V2 (Scaled)',
            yaxis_title='Feature V3 (Scaled)',
            hovermode='closest'
        )
        st.plotly_chart(fig_scatter2, width='stretch')

except FileNotFoundError:
    st.error("❌ Dataset not found. Please ensure transaction.csv exists in the data/ folder.")
except Exception as e:
    st.error(f"❌ Error: {str(e)}")
