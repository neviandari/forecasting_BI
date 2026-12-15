import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from sklearn.metrics import mean_absolute_percentage_error, mean_absolute_error

st.set_page_config(page_title="Dashboard Ritel Online", page_icon=":material/analytics:", layout="wide")

st.title("DASBOARD RITEL ONLINE", icon=":material/analytics:", anchor=False)
with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
    st.caption("Kinerja penjualan • Analisis negara & produk • Forecast pendapatan 12 minggu")
    st.badge("Business intelligence", icon=":material/verified:", color="violet")

@st.cache_data(show_spinner="Memuat dan membersihkan data transaksi...")
def load_data(file):
    raw = pd.read_csv(file)
    clean = raw.dropna(subset=["Description"]).copy()
    clean["Invoice"] = clean["Invoice"].astype(str)
    clean = clean[~clean["Invoice"].str.startswith("C")]
    clean = clean[(clean["Quantity"] > 0) & (clean["Price"] > 0)]
    clean["InvoiceDate"] = pd.to_datetime(clean["InvoiceDate"])
    clean["Revenue"] = clean["Quantity"] * clean["Price"]
    clean["Description"] = clean["Description"].str.strip()
    return clean

@st.cache_data(show_spinner="Menghitung agregasi dashboard...")
def aggregate(clean):
    country = (clean.groupby("Country", as_index=False)
        .agg(total_revenue=("Revenue","sum"), total_orders=("Invoice","nunique"), total_qty=("Quantity","sum"))
        .sort_values("total_revenue", ascending=False))
    product = (clean.groupby(["StockCode","Description"], as_index=False)
        .agg(total_revenue=("Revenue","sum"), total_qty=("Quantity","sum"), avg_price=("Price","mean"))
        .sort_values("total_revenue", ascending=False).head(15))
    monthly = (clean.assign(YearMonth=clean["InvoiceDate"].dt.to_period("M").astype(str))
        .groupby(["YearMonth","Country"], as_index=False)
        .agg(revenue=("Revenue","sum"), orders=("Invoice","nunique")))
    weekly = (clean.set_index("InvoiceDate").resample("W-MON")["Revenue"].sum().reset_index())
    weekly.columns = ["tanggal","revenue"]
    weekly = weekly[weekly["revenue"] > 0].reset_index(drop=True)
    if len(weekly) > 10:
        weekly = weekly.iloc[1:-1].reset_index(drop=True)
    return country, product, monthly, weekly

def money(v):
    return f"£{v:,.0f}"

uploaded = st.sidebar.file_uploader("Upload online_retail_II.csv", type=["csv"])
default_path = Path(__file__).with_name("online_retail_II.csv")
source = uploaded if uploaded is not None else (str(default_path) if default_path.exists() else None)

if source is None:
    st.info("Upload dengan format file CSV ")
    st.stop()

try:
    clean = load_data(source)
except Exception as e:
    st.error(f"File gagal dibaca: {e}")
    st.stop()

country, product, monthly, weekly = aggregate(clean)

st.sidebar.header("Filter Dashboard")
countries = sorted(clean["Country"].dropna().unique().tolist())
selected = st.sidebar.multiselect("Negara", countries, default=countries)
date_min, date_max = clean["InvoiceDate"].min().date(), clean["InvoiceDate"].max().date()
date_range = st.sidebar.date_input("Rentang tanggal", value=(date_min, date_max), min_value=date_min, max_value=date_max)

if isinstance(date_range, tuple) and len(date_range) == 2:
    start_date, end_date = date_range
else:
    start_date, end_date = date_min, date_max

mask = clean["Country"].isin(selected) & clean["InvoiceDate"].dt.date.between(start_date, end_date)
filtered = clean.loc[mask].copy()

if filtered.empty:
    st.warning("Tidak ada transaksi untuk filter yang dipilih.")
    st.stop()

# Zona penting paling atas dalam pola F
revenue = filtered["Revenue"].sum()
orders = filtered["Invoice"].nunique()
quantity = filtered["Quantity"].sum()
customers = filtered["Customer ID"].nunique()

kpi_week = (filtered.set_index("InvoiceDate").resample("W-MON")["Revenue"].sum().tail(8).tolist())
with st.container(horizontal=True):
    st.metric("Total pendapatan", money(revenue), border=True, chart_data=kpi_week, chart_type="area")
    st.metric("Total pesanan", f"{orders:,}", border=True)
    st.metric("Unit terjual", f"{quantity:,}", border=True)
    st.metric("Pelanggan unik", f"{customers:,}", border=True)

st.caption("Ringkasan aktif berdasarkan negara dan rentang tanggal yang dipilih.")

st.divider()

# Arah pandang kedua: tren paling luas, disusul negara
left, right = st.columns([1.65, 1])
with left:
    with st.container(border=True):
        st.subheader("Tren pendapatan", icon=":material/show_chart:")
        trend = (filtered.set_index("InvoiceDate").resample("W-MON")["Revenue"].sum()
                 .reset_index().rename(columns={"InvoiceDate":"Week","Revenue":"Revenue"}))
        fig = px.line(trend, x="Week", y="Revenue", markers=True,
                      labels={"Revenue":"Pendapatan (£)","Week":"Minggu"})
        fig.update_traces(line_color="#5B5BD6", line_width=3)
        fig.update_layout(height=350, margin=dict(l=10,r=10,t=25,b=10), plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, width="stretch")
with right:
    with st.container(border=True):
        st.subheader("Pendapatan berdasarkan negara", icon=":material/public:")
        ctry = (filtered.groupby("Country",as_index=False)["Revenue"].sum()
                .sort_values("Revenue",ascending=True).tail(12))
        fig = px.bar(ctry, x="Revenue", y="Country", orientation="h",
                     labels={"Revenue":"Pendapatan (£)","Country":"Negara"})
        fig.update_traces(marker_color="#0F9D8A")
        fig.update_layout(height=350, margin=dict(l=10,r=10,t=25,b=10), plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, width="stretch", alt="Pendapatan tertinggi terkonsentrasi pada negara dengan nilai penjualan terbesar")

# Second scan row
col_a,col_b = st.columns([1,1])
with col_a:
    st.subheader("Top 15 Products by Revenue")
    p = (filtered.groupby(["StockCode","Description"],as_index=False)
         .agg(Revenue=("Revenue","sum"), Units=("Quantity","sum"))
         .sort_values("Revenue",ascending=False).head(15).sort_values("Revenue"))
    p["Product"] = p["StockCode"].astype(str) + " · " + p["Description"].str.slice(0,38)
    fig = px.bar(p, x="Revenue", y="Product", orientation="h", hover_data=["Units"],
                 labels={"Revenue":"Revenue (£)","Product":"Product"})
    fig.update_traces(marker_color="#7c3aed")
    fig.update_layout(height=470, margin=dict(l=10,r=10,t=25,b=10), plot_bgcolor="white", paper_bgcolor="white")
    st.plotly_chart(fig, use_container_width=True)
with col_b:
    st.subheader("Monthly Revenue")
    monthly_filtered = (filtered.assign(Month=filtered["InvoiceDate"].dt.to_period("M").astype(str))
                        .groupby("Month",as_index=False)["Revenue"].sum())
    fig = px.bar(monthly_filtered, x="Month", y="Revenue", labels={"Revenue":"Revenue (£)","Month":"Month"})
    fig.update_traces(marker_color="#14b8a6")
    fig.update_layout(height=470, margin=dict(l=10,r=10,t=25,b=10), plot_bgcolor="white", paper_bgcolor="white")
    st.plotly_chart(fig, use_container_width=True)

st.divider()
st.subheader("Revenue Forecast | 12 Minggu ke Depan")
st.caption("Forecast memakai Holt-Winters Exponential Smoothing (trend aditif, seasonality aditif 4 minggu), mengikuti pipeline notebook. Model dilatih pada seluruh data mingguan yang tersedia.")
if len(weekly) <= 16:
    st.warning("Data mingguan terlalu sedikit untuk evaluasi train-test 12 minggu dan forecasting yang stabil.")
else:
    train = weekly.iloc[:-12]
    test = weekly.iloc[-12:]
    try:
        eval_model = ExponentialSmoothing(train["revenue"], trend="add", seasonal="add", seasonal_periods=4).fit()
        pred_test = eval_model.forecast(12)
        mape = mean_absolute_percentage_error(test["revenue"], pred_test) * 100
        mae = mean_absolute_error(test["revenue"], pred_test)
        final_model = ExponentialSmoothing(weekly["revenue"], trend="add", seasonal="add", seasonal_periods=4).fit()
        forecast_values = final_model.forecast(12)
        future_dates = pd.date_range(start=weekly["tanggal"].iloc[-1] + pd.Timedelta(weeks=1), periods=12, freq="W-MON")
        resid_std = np.std(final_model.resid)
        f1,f2,f3 = st.columns(3)
        f1.metric("MAPE (12-week test)", f"{mape:.2f}%")
        f2.metric("MAE (12-week test)", money(mae))
        f3.metric("Forecast Horizon", "12 minggu")
        fig = go.Figure()
        hist = weekly.tail(40)
        fig.add_trace(go.Scatter(x=hist["tanggal"],y=hist["revenue"],mode="lines",name="Aktual historis",line=dict(color="#2563eb",width=3)))
        fig.add_trace(go.Scatter(x=future_dates,y=forecast_values.values,mode="lines+markers",name="Forecast",line=dict(color="#f97316",width=3,dash="dash")))
        fig.add_trace(go.Scatter(x=list(future_dates)+list(future_dates[::-1]),
            y=list(np.maximum(0,forecast_values.values-1.96*resid_std))+list((forecast_values.values+1.96*resid_std)[::-1]),
            fill="toself",fillcolor="rgba(249,115,22,0.14)",line=dict(color="rgba(255,255,255,0)"),
            name="Rentang estimasi ±1.96 SD"))
        fig.update_layout(height=390, margin=dict(l=10,r=10,t=25,b=10), plot_bgcolor="white",paper_bgcolor="white",
                          yaxis_title="Revenue (£)",xaxis_title="Week")
        st.plotly_chart(fig,use_container_width=True)
        forecast_table = pd.DataFrame({"Tanggal":future_dates, "Forecast (£)":forecast_values.values,
            "Lower bound (£)":np.maximum(0,forecast_values.values-1.96*resid_std),
            "Upper bound (£)":forecast_values.values+1.96*resid_std})
        st.dataframe(forecast_table.style.format({"Forecast (£)":"£{:,.2f}","Lower bound (£)":"£{:,.2f}","Upper bound (£)":"£{:,.2f}"}), use_container_width=True, hide_index=True)
    except Exception as e:
        st.error(f"Model forecasting gagal dijalankan: {e}")

with st.expander("Detail transaksi (baris teratas)"):
    st.dataframe(filtered[["Invoice","InvoiceDate","StockCode","Description","Quantity","Price","Revenue","Country"]].head(500),
                 use_container_width=True, hide_index=True)

st.caption(f"Data setelah cleaning: {len(clean):,} baris • Periode: {clean['InvoiceDate'].min():%d %b %Y} – {clean['InvoiceDate'].max():%d %b %Y} • Mata uang mengikuti kolom Price pada dataset (£).")
