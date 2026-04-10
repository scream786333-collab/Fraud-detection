import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from pathlib import Path

st.set_page_config(page_title="Overview", page_icon="📊", layout="wide")

st.title("📊 Overview")
st.markdown("---")

data_path = Path(__file__).parent.parent.parent / "data" / "transaction.csv"

try:
    @st.cache_data
    def load_data():
        return pd.read_csv(data_path)
    
    df = load_data()
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric(
            "Total Transactions",
            f"{len(df):,}",
            delta=None
        )
    
    with col2:
        fraud_count = (df['Class'] == 1).sum()
        st.metric(
            "Fraudulent Cases",
            f"{fraud_count:,}",
            delta=f"{(fraud_count / len(df) * 100):.2f}%"
        )
    
    with col3:
        legitimate_count = (df['Class'] == 0).sum()
        st.metric(
            "Legitimate Cases",
            f"{legitimate_count:,}",
            delta=f"{(legitimate_count / len(df) * 100):.2f}%"
        )
    
    with col4:
        avg_amount = df['Amount'].mean()
        st.metric(
            "Average Amount",
            f"${avg_amount:.2f}",
            delta=None
        )
    
    st.markdown("---")
    
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📈 Distribution", 
        "📊 Amount Analysis", 
        "📉 Fraud Patterns",
        "💰 Amount Boxplot",
        "📋 Dataset Preview"
    ])
    
    with tab1:
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Fraud vs Non-Fraud Distribution")
            fraud_counts = df['Class'].value_counts()
            fig_pie = go.Figure(data=[go.Pie(
                labels=['Legitimate', 'Fraudulent'],
                values=[fraud_counts[0], fraud_counts[1]],
                marker=dict(colors=['#00d084', '#ff6b6b']),
                textposition='inside',
                textinfo='label+percent'
            )])
            fig_pie.update_layout(
                template='plotly_dark',
                height=400,
                showlegend=True
            )
            st.plotly_chart(fig_pie, width='stretch')
        
        with col2:
            st.subheader("Transaction Count Distribution")
            class_labels = ['Legitimate', 'Fraudulent']
            fig_bar = go.Figure(data=[
                go.Bar(
                    x=class_labels,
                    y=[fraud_counts[0], fraud_counts[1]],
                    marker=dict(color=['#00d084', '#ff6b6b']),
                    text=[fraud_counts[0], fraud_counts[1]],
                    textposition='outside'
                )
            ])
            fig_bar.update_layout(
                template='plotly_dark',
                height=400,
                xaxis_title='Transaction Type',
                yaxis_title='Count',
                showlegend=False
            )
            st.plotly_chart(fig_bar, width='stretch')
    
    with tab2:
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Amount Distribution - All Transactions")
            fig_hist = go.Figure(data=[
                go.Histogram(
                    x=df['Amount'],
                    nbinsx=50,
                    marker=dict(color='#00d084'),
                    name='Amount'
                )
            ])
            fig_hist.update_layout(
                template='plotly_dark',
                height=400,
                xaxis_title='Amount ($)',
                yaxis_title='Frequency',
                showlegend=False
            )
            st.plotly_chart(fig_hist, width='stretch')
        
        with col2:
            st.subheader("Amount by Transaction Type")
            fig_box_all = go.Figure()
            
            legitimate = df[df['Class'] == 0]['Amount']
            fraudulent = df[df['Class'] == 1]['Amount']
            
            fig_box_all.add_trace(go.Box(
                y=legitimate,
                name='Legitimate',
                marker=dict(color='#00d084'),
                boxmean='sd'
            ))
            fig_box_all.add_trace(go.Box(
                y=fraudulent,
                name='Fraudulent',
                marker=dict(color='#ff6b6b'),
                boxmean='sd'
            ))
            
            fig_box_all.update_layout(
                template='plotly_dark',
                height=400,
                yaxis_title='Amount ($)',
                showlegend=True
            )
            st.plotly_chart(fig_box_all, width='stretch')
    
    with tab3:
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Fraud Rate Statistics")
            
            fraud_pct = (df['Class'] == 1).sum() / len(df) * 100
            legitimate_pct = (df['Class'] == 0).sum() / len(df) * 100
            
            stats_data = {
                'Metric': ['Fraud Rate', 'Legitimate Rate', 'Total Transactions', 'Fraud Cases'],
                'Value': [f'{fraud_pct:.2f}%', f'{legitimate_pct:.2f}%', f'{len(df):,}', f'{(df["Class"] == 1).sum():,}']
            }
            stats_df = pd.DataFrame(stats_data)
            st.dataframe(stats_df, width='stretch', hide_index=True)
            
            st.metric("Average Transaction Amount (Legitimate)", f"${df[df['Class'] == 0]['Amount'].mean():.2f}")
            st.metric("Average Transaction Amount (Fraud)", f"${df[df['Class'] == 1]['Amount'].mean():.2f}")
            st.metric("Max Transaction Amount", f"${df['Amount'].max():.2f}")
            st.metric("Min Transaction Amount", f"${df['Amount'].min():.2f}")
        
        with col2:
            st.subheader("Amount Statistics by Class")
            
            fig_violin = go.Figure()
            
            fig_violin.add_trace(go.Violin(
                x=['Legitimate'] * len(df[df['Class'] == 0]),
                y=df[df['Class'] == 0]['Amount'],
                name='Legitimate',
                side='negative',
                meanline_visible=True,
                marker=dict(color='#00d084'),
                points=False
            ))
            
            fig_violin.add_trace(go.Violin(
                x=['Fraudulent'] * len(df[df['Class'] == 1]),
                y=df[df['Class'] == 1]['Amount'],
                name='Fraudulent',
                side='positive',
                meanline_visible=True,
                marker=dict(color='#ff6b6b'),
                points=False
            ))
            
            fig_violin.update_layout(
                template='plotly_dark',
                height=400,
                yaxis_title='Amount ($)',
                violinmode='group'
            )
            st.plotly_chart(fig_violin, width='stretch')
    
    with tab4:
        st.subheader("Amount Distribution - Detailed Boxplot")
        
        fig_detailed_box = go.Figure()
        
        fig_detailed_box.add_trace(go.Box(
            y=df['Amount'],
            name='All Transactions',
            marker=dict(color='#00d084'),
            boxmean='sd',
            jitter=0.3,
            pointpos=-1.8,
            boxpoints='outliers'
        ))
        
        fig_detailed_box.update_layout(
            template='plotly_dark',
            height=500,
            yaxis_title='Amount ($)',
            title='Transaction Amount Distribution with Outliers',
            showlegend=True
        )
        st.plotly_chart(fig_detailed_box, width='stretch')
    
    with tab5:
        st.subheader("Dataset Preview")
        
        with st.expander("📋 View Full Dataset Sample (First 100 rows)"):
            st.dataframe(df.head(100), width='stretch')
        
        with st.expander("📊 Dataset Statistics"):
            st.write(df.describe())
        
        with st.expander("ℹ️ Dataset Info"):
            col1, col2 = st.columns(2)
            with col1:
                st.write(f"**Rows**: {len(df):,}")
                st.write(f"**Columns**: {len(df.columns)}")
                st.write(f"**Memory Usage**: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
            with col2:
                st.write("**Column Types**")
                for col_name, dtype in df.dtypes.items():
                    st.write(f"- {col_name}: {dtype}")

except FileNotFoundError:
    st.error("❌ Dataset not found. Please ensure transaction.csv exists in the data/ folder.")
except Exception as e:
    st.error(f"❌ Error loading data: {str(e)}")
