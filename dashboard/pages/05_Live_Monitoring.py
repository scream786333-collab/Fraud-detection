import streamlit as st
import pandas as pd
import numpy as np
import pickle
from pathlib import Path
import plotly.graph_objects as go
import time
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="Live Monitoring", page_icon="📡", layout="wide")

st.title("📡 Live Monitoring")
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
        feature_cols = [f'V{i}' for i in range(1, 29)] + ['Amount']
        X = df[feature_cols].values
        
        scaler = StandardScaler()
        scaler.fit(X)
        
        st.markdown("### Simulated Real-Time Transaction Monitoring")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            num_transactions = st.slider("Transactions to Monitor", 10, 100, 30)
        
        with col2:
            refresh_rate = st.slider("Refresh Rate (seconds)", 1, 5, 2)
        
        with col3:
            auto_refresh = st.checkbox("Auto-Refresh", value=True)
        
        st.markdown("---")
        
        monitor_placeholder = st.empty()
        chart_placeholder = st.empty()
        alerts_placeholder = st.empty()
        high_risk_placeholder = st.empty()
        
        def generate_transactions(n=30):
            """Generate simulated transactions from dataset"""
            sampled_df = df.sample(n=min(n, len(df)), random_state=None)
            X_sampled = sampled_df[feature_cols].values
            X_scaled = scaler.transform(X_sampled)
            
            predictions = model.predict(X_scaled)
            probabilities = model.predict_proba(X_scaled)[:, 1]
            
            transactions = []
            for i, (pred, prob) in enumerate(zip(predictions, probabilities)):
                amount = sampled_df.iloc[i]['Amount']
                risk_score = min(prob * 100 + (amount / 1000) * 10, 100)
                
                if risk_score < 30:
                    risk_level = "LOW"
                elif risk_score < 60:
                    risk_level = "MEDIUM"
                elif risk_score < 80:
                    risk_level = "HIGH"
                else:
                    risk_level = "CRITICAL"
                
                transactions.append({
                    'Transaction ID': f'TXN_{int(time.time() * 1000) + i}',
                    'Amount': amount,
                    'Fraud Prob': prob,
                    'Risk Score': risk_score,
                    'Risk Level': risk_level,
                    'Status': 'Fraudulent' if pred == 1 else 'Legitimate',
                    'Timestamp': pd.Timestamp.now() - pd.Timedelta(seconds=i*2)
                })
            
            return pd.DataFrame(transactions)
        
        transactions_df = generate_transactions(num_transactions)
        
        with monitor_placeholder.container():
            st.subheader("Real-Time Transactions")
            
            columns_to_show = ['Transaction ID', 'Amount', 'Risk Score', 'Risk Level', 'Status']
            display_df = transactions_df[columns_to_show].copy()
            display_df['Risk Score'] = display_df['Risk Score'].apply(lambda x: f"{x:.1f}")
            display_df['Amount'] = display_df['Amount'].apply(lambda x: f"${x:.2f}")
            
            st.dataframe(display_df, width='stretch', hide_index=True)
        
        with chart_placeholder.container():
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("Risk Distribution Over Time")
                
                fig_time = go.Figure()
                
                fig_time.add_trace(go.Scatter(
                    x=transactions_df['Timestamp'],
                    y=transactions_df['Risk Score'],
                    mode='markers+lines',
                    name='Risk Score',
                    marker=dict(
                        color=transactions_df['Risk Score'],
                        colorscale='RdYlGn_r',
                        size=8,
                        showscale=True,
                        colorbar=dict(title='Risk Score'),
                        line=dict(width=1, color='white')
                    ),
                    line=dict(color='rgba(200, 200, 200, 0.3)', width=1),
                    hovertemplate='<b>%{x|%H:%M:%S}</b><br>Risk: %{y:.1f}<extra></extra>'
                ))
                
                fig_time.update_layout(
                    template='plotly_dark',
                    height=400,
                    xaxis_title='Time',
                    yaxis_title='Risk Score',
                    hovermode='x unified'
                )
                st.plotly_chart(fig_time, width='stretch')
            
            with col2:
                st.subheader("Risk Level Distribution")
                
                risk_counts = transactions_df['Risk Level'].value_counts()
                risk_order = ['LOW', 'MEDIUM', 'HIGH', 'CRITICAL']
                risk_counts = risk_counts.reindex(risk_order, fill_value=0)
                
                colors = {'LOW': '#00d084', 'MEDIUM': '#ffa500', 'HIGH': '#ff6b6b', 'CRITICAL': '#8b0000'}
                color_list = [colors.get(level, '#808080') for level in risk_counts.index]
                
                fig_dist = go.Figure(data=[
                    go.Bar(
                        x=risk_counts.index,
                        y=risk_counts.values,
                        marker=dict(color=color_list),
                        text=risk_counts.values,
                        textposition='outside'
                    )
                ])
                
                fig_dist.update_layout(
                    template='plotly_dark',
                    height=400,
                    xaxis_title='Risk Level',
                    yaxis_title='Count',
                    showlegend=False
                )
                st.plotly_chart(fig_dist, width='stretch')
        
        with alerts_placeholder.container():
            st.subheader("🚨 Fraud Alerts")
            
            high_risk_txns = transactions_df[transactions_df['Risk Level'].isin(['HIGH', 'CRITICAL'])]
            
            if len(high_risk_txns) > 0:
                for idx, row in high_risk_txns.iterrows():
                    if row['Risk Level'] == 'CRITICAL':
                        color = '#8b0000'
                        icon = '🚨'
                    else:
                        color = '#ff6b6b'
                        icon = '⚠️'
                    
                    st.markdown(f"""
                    <div style='
                        background-color: {color};
                        color: white;
                        padding: 1rem;
                        border-radius: 8px;
                        margin-bottom: 0.5rem;
                    '>
                        <strong>{icon} {row['Transaction ID']}</strong> | Amount: ${row['Amount']:.2f} | Risk: {row['Risk Score']:.1f}
                    </div>
                    """, unsafe_allow_html=True)
            else:
                st.info("✓ No high-risk transactions detected")
        
        with high_risk_placeholder.container():
            st.subheader("📊 Top 10 High-Risk Transactions")
            
            top_risk = transactions_df.nlargest(10, 'Risk Score')[['Transaction ID', 'Amount', 'Risk Score', 'Risk Level', 'Fraud Prob']]
            top_risk['Amount'] = top_risk['Amount'].apply(lambda x: f"${x:.2f}")
            top_risk['Risk Score'] = top_risk['Risk Score'].apply(lambda x: f"{x:.1f}")
            top_risk['Fraud Prob'] = top_risk['Fraud Prob'].apply(lambda x: f"{x*100:.2f}%")
            
            st.dataframe(top_risk, width='stretch', hide_index=True)
        
        st.markdown("---")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            total_txns = len(transactions_df)
            st.metric("Total Transactions", f"{total_txns}")
        
        with col2:
            fraud_detected = len(transactions_df[transactions_df['Status'] == 'Fraudulent'])
            fraud_rate = (fraud_detected / total_txns * 100) if total_txns > 0 else 0
            st.metric("Fraudulent Detected", f"{fraud_detected} ({fraud_rate:.2f}%)")
        
        with col3:
            avg_risk = transactions_df['Risk Score'].mean()
            st.metric("Average Risk Score", f"{avg_risk:.1f}")
        
        st.markdown("---")
        
        st.info("""
        **Monitoring System Information:**
        - Transactions are simulated from the training dataset
        - Risk scores are calculated based on model prediction probability and transaction amount
        - Alerts are triggered for HIGH and CRITICAL risk transactions
        - The system updates in real-time with new transaction samples
        
        **Risk Levels:**
        - 🟢 LOW: Risk Score < 30
        - 🟡 MEDIUM: Risk Score 30-60
        - 🔴 HIGH: Risk Score 60-80
        - 🔴🔴 CRITICAL: Risk Score > 80
        """)

except FileNotFoundError:
    st.error("❌ Dataset or Model not found. Please ensure both files exist.")
except Exception as e:
    st.error(f"❌ Error: {str(e)}")
