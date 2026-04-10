import streamlit as st
import pandas as pd
import numpy as np
import pickle
from pathlib import Path
import plotly.graph_objects as go
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="Prediction", page_icon="🔮", layout="wide")

st.title("🔮 Prediction")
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
    def load_training_data():
        return pd.read_csv(data_path)
    
    model = load_model()
    df_train = load_training_data()
    
    def train_model_ui():
        import sys
        from pathlib import Path as _P
        project_root = Path.cwd()
        src_path = project_root / "src"
        if str(src_path) not in sys.path:
            sys.path.insert(0, str(src_path))
        from src.preprocess import load_data, preprocess_data, split_data
        from src.train import train_model, save_model, evaluate_model
        df_train_local = load_data(data_path)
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
                st.success("Model trained and available.")
                st.rerun()
    else:
        st.success("✓ Model loaded successfully")
        
        st.markdown("---")
        
        tab1, tab2 = st.tabs(["🧪 Single Prediction", "📊 Risk Assessment"])
        
        with tab1:
            st.subheader("Enter Transaction Details")
            
            col1, col2 = st.columns(2)
            
            with col1:
                amount = st.number_input(
                    "Transaction Amount ($)",
                    min_value=0.0,
                    max_value=25691.0,
                    value=100.0,
                    step=1.0
                )
            
            with col2:
                st.write("")
                st.write("")
                st.info(f"📊 Amount entered: **${amount:.2f}**")
            
            st.write("### Feature Values (V1-V28)")
            
            feature_cols = [f'V{i}' for i in range(1, 29)]
            feature_values = {}
            
            cols = st.columns(4)
            
            for idx, feature in enumerate(feature_cols):
                col_idx = idx % 4
                
                min_val = float(df_train[feature].min())
                max_val = float(df_train[feature].max())
                
                feature_values[feature] = cols[col_idx].slider(
                    feature,
                    min_value=min_val,
                    max_value=max_val,
                    value=0.0,
                    step=(max_val - min_val) / 100
                )
            
            st.markdown("---")
            
            if st.button("🔍 Predict Transaction Status", use_container_width=True, type="primary"):
                features_list = [feature_values[f'V{i}'] for i in range(1, 29)] + [amount]
                features_array = np.array(features_list).reshape(1, -1)
                
                scaler = StandardScaler()
                df_features = df_train[[f'V{i}' for i in range(1, 29)] + ['Amount']]
                scaler.fit(df_features)
                features_scaled = scaler.transform(features_array)
                
                prediction = model.predict(features_scaled)[0]
                probability = model.predict_proba(features_scaled)[0]
                
                fraud_prob = probability[1]
                legitimate_prob = probability[0]
                
                st.markdown("---")
                
                col1, col2 = st.columns(2)
                
                with col1:
                    if prediction == 0:
                        st.markdown("""
                        <div style='
                            background-color: #00d084;
                            color: white;
                            padding: 2rem;
                            border-radius: 10px;
                            text-align: center;
                            box-shadow: 0 4px 6px rgba(0, 208, 132, 0.3);
                        '>
                            <h2 style='margin: 0;'>✓ LEGITIMATE</h2>
                            <p style='margin: 0.5rem 0 0 0; font-size: 1.1rem;'>Transaction is Safe</p>
                        </div>
                        """, unsafe_allow_html=True)
                    else:
                        st.markdown("""
                        <div style='
                            background-color: #ff6b6b;
                            color: white;
                            padding: 2rem;
                            border-radius: 10px;
                            text-align: center;
                            box-shadow: 0 4px 6px rgba(255, 107, 107, 0.3);
                        '>
                            <h2 style='margin: 0;'>⚠️ FRAUDULENT</h2>
                            <p style='margin: 0.5rem 0 0 0; font-size: 1.1rem;'>Transaction is Suspicious</p>
                        </div>
                        """, unsafe_allow_html=True)
                
                with col2:
                    st.subheader("Prediction Confidence")
                    
                    fig_gauge = go.Figure(go.Indicator(
                        mode="gauge+number+delta",
                        value=legitimate_prob * 100,
                        domain={'x': [0, 1], 'y': [0, 1]},
                        title={'text': "Legitimate Probability (%)"},
                        delta={'reference': 50, 'increasing': {'color': '#00d084'}},
                        gauge={
                            'axis': {'range': [0, 100]},
                            'bar': {'color': '#00d084'},
                            'steps': [
                                {'range': [0, 25], 'color': '#ff6b6b'},
                                {'range': [25, 50], 'color': '#ffa500'},
                                {'range': [50, 75], 'color': '#ffde00'},
                                {'range': [75, 100], 'color': '#00d084'}
                            ],
                            'threshold': {
                                'line': {'color': 'red', 'width': 2},
                                'thickness': 0.75,
                                'value': 50
                            }
                        }
                    ))
                    fig_gauge.update_layout(
                        template='plotly_dark',
                        height=350,
                        margin=dict(l=0, r=0, t=50, b=0)
                    )
                    st.plotly_chart(fig_gauge, width='stretch')
                
                st.markdown("---")
                
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.metric("Fraud Probability", f"{fraud_prob*100:.2f}%", delta=None)
                
                with col2:
                    st.metric("Legitimate Probability", f"{legitimate_prob*100:.2f}%", delta=None)
                
                with col3:
                    st.metric("Amount", f"${amount:.2f}", delta=None)
        
        with tab2:
            st.subheader("Risk Score Analysis")
            
            st.write("Set transaction parameters and analyze risk:")
            
            rcol1, rcol2 = st.columns(2)
            
            with rcol1:
                r_amount = st.slider(
                    "Amount for Risk Analysis",
                    min_value=0.0,
                    max_value=25691.0,
                    value=500.0,
                    step=1.0
                )
                
                r_v1 = st.slider("V1 Feature", min_value=-10.0, max_value=10.0, value=0.0)
                r_v2 = st.slider("V2 Feature", min_value=-10.0, max_value=10.0, value=0.0)
            
            with rcol2:
                r_v3 = st.slider("V3 Feature", min_value=-10.0, max_value=10.0, value=0.0)
                r_v4 = st.slider("V4 Feature", min_value=-10.0, max_value=10.0, value=0.0)
                r_v5 = st.slider("V5 Feature", min_value=-10.0, max_value=10.0, value=0.0)
            
            if st.button("📊 Analyze Risk", use_container_width=True):
                risk_features = [r_v1, r_v2, r_v3, r_v4, 0] + [0] * 23 + [r_amount]
                risk_array = np.array(risk_features).reshape(1, -1)
                
                scaler = StandardScaler()
                df_features = df_train[[f'V{i}' for i in range(1, 29)] + ['Amount']]
                scaler.fit(df_features)
                risk_scaled = scaler.transform(risk_array)
                
                risk_pred = model.predict(risk_scaled)[0]
                risk_prob = model.predict_proba(risk_scaled)[0][1]
                
                risk_score = min(risk_prob * 100 + (r_amount / 1000) * 10, 100)
                
                if risk_score < 30:
                    risk_level = "LOW"
                    risk_color = "#00d084"
                elif risk_score < 60:
                    risk_level = "MEDIUM"
                    risk_color = "#ffa500"
                elif risk_score < 80:
                    risk_level = "HIGH"
                    risk_color = "#ff6b6b"
                else:
                    risk_level = "CRITICAL"
                    risk_color = "#8b0000"
                
                st.markdown(f"""
                <div style='
                    background-color: {risk_color};
                    color: white;
                    padding: 1.5rem;
                    border-radius: 10px;
                    text-align: center;
                    margin: 1rem 0;
                '>
                    <h3 style='margin: 0;'>Risk Level: {risk_level}</h3>
                    <p style='margin: 0.5rem 0 0 0; font-size: 1.2rem;'>Score: {risk_score:.1f}/100</p>
                </div>
                """, unsafe_allow_html=True)
                
                col1, col2 = st.columns(2)
                
                with col1:
                    fig_risk_gauge = go.Figure(go.Indicator(
                        mode="gauge+number",
                        value=risk_score,
                        domain={'x': [0, 1], 'y': [0, 1]},
                        title={'text': "Risk Score"},
                        gauge={
                            'axis': {'range': [0, 100]},
                            'bar': {'color': risk_color},
                            'steps': [
                                {'range': [0, 30], 'color': 'rgba(0, 208, 132, 0.2)'},
                                {'range': [30, 60], 'color': 'rgba(255, 165, 0, 0.2)'},
                                {'range': [60, 80], 'color': 'rgba(255, 107, 107, 0.2)'},
                                {'range': [80, 100], 'color': 'rgba(139, 0, 0, 0.2)'}
                            ]
                        }
                    ))
                    fig_risk_gauge.update_layout(template='plotly_dark', height=400)
                    st.plotly_chart(fig_risk_gauge, width='stretch')
                
                with col2:
                    st.subheader("Risk Metrics")
                    st.metric("Fraud Probability", f"{risk_prob*100:.2f}%")
                    st.metric("Amount Factor", f"{min(r_amount/1000, 1.0)*100:.1f}%")
                    st.metric("Total Risk Score", f"{risk_score:.1f}")

except FileNotFoundError as e:
    st.error(f"❌ File not found: {str(e)}")
except Exception as e:
    st.error(f"❌ Error: {str(e)}")
