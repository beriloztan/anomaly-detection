import streamlit as st
import pandas as pd
import plotly.express as px
import pickle

st.set_page_config(page_title="Fraud Detection Dashboard", layout="wide")

# Veri ve modeli yükle
df = pd.read_csv('data/creditcard_clean.csv')
with open('data/fraud_model.pkl', 'rb') as f:
    model = pickle.load(f)

# Başlık
st.title("Credit Card Fraud Detection")
st.markdown("Kredi kartı sahtekarlığı tespiti — 284.807 işlem analizi.")

# Üst metrikler
col1, col2, col3, col4 = st.columns(4)
col1.metric("Toplam İşlem", f"{len(df):,}")
col2.metric("Sahte İşlem", f"{df['Class'].sum():,}")
col3.metric("Sahte Oran", f"%{df['Class'].mean()*100:.3f}")
col4.metric("Toplam Tutar", f"${df['Amount'].sum():,.0f}")

# Grafikler
col1, col2 = st.columns(2)

with col1:
    fig = px.pie(
        names=['Normal', 'Sahte'],
        values=[df['Class'].value_counts()[0], df['Class'].value_counts()[1]],
        title='İşlem Dağılımı',
        color_discrete_sequence=['steelblue', 'tomato']
    )
    st.plotly_chart(fig, use_container_width=True)

with col2:
    fig2 = px.histogram(
        df, x='Amount',
        color=df['Class'].map({0: 'Normal', 1: 'Sahte'}),
        title='İşlem Tutarı Dağılımı',
        color_discrete_map={'Normal': 'steelblue', 'Sahte': 'tomato'},
        barmode='overlay', opacity=0.7, range_x=[0, 500]
    )
    st.plotly_chart(fig2, use_container_width=True)

# Sahte işlemler tablosu
st.subheader("Tespit Edilen Sahte İşlemler")
sahte = df[df['Class'] == 1][['Amount', 'Time']].head(10)
sahte.columns = ['Tutar ($)', 'Zaman']
st.dataframe(sahte)
