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

st.set_page_config(page_title="DASBOARD RITEL ONLINE", page_icon=":material/analytics:", layout="wide")

st.title("DASBOARD RITEL ONLINE ", icon=":material/analytics:", anchor=False)
with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
    st.caption("Kinerja penjualan • Analisis negara & produk • Forecast pendapatan 12 minggu")
    st.badge("Business intelligence", icon=":material/verified:", color="gray")

@st.cache_data(show_spinner="Memuat dan membersihkan data transaksi...")
def load_data(file):
    raw = pd.read_csv(file)
    clean = raw.dropna(subset=["Description"]).copy()
    clean["Invoice"] = clean["Invoice"].astype(str)
    clean = clean[~clean["Invoice"].str.startswith("C")]
    clean = clean[(clean["Quantity"] > 0) & (clean["Price"] > 0)].copy()
    clean["InvoiceDate"] = pd.to_datetime(clean["InvoiceDate"])
    clean["Revenue"] = clean["Quantity"] * clean["Price"]
    clean["Description"] = clean["Description"].str.strip()
    return clean

@st.cache_data(show_spinner="Menghitung data mingguan...")
def build_weekly(clean):
    weekly = clean.set_index("InvoiceDate").resample("W-MON")["Revenue"].sum().reset_index()
    weekly.columns = ["tanggal", "revenue"]
    weekly = weekly[weekly["revenue"] > 0].reset_index(drop=True)
    if len(weekly) > 10:
        weekly = weekly.iloc[1:-1].reset_index(drop=True)
    return weekly

def money(value):
    return f"£{value:,.0f}"

uploaded = st.sidebar.file_uploader("Unggah CSV ritel", type=["csv"])
default_path = Path(__file__).with_name("online_retail_II.csv")
source = uploaded if uploaded is not None else (str(default_path) if default_path.exists() else None)

if source is None:
    st.info("Unggah File data melalui sidebar (Format CSV)")
    st.stop()

try:
    clean = load_data(source)
except Exception as exc:
    st.error(f"File gagal dibaca: {exc}")
    st.stop()

weekly = build_weekly(clean)

st.sidebar.header("Filter dashboard")
countries = sorted(clean["Country"].dropna().unique().tolist())
selected = st.sidebar.pills("Negara", countries, selection_mode="multi", default=countries)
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

revenue = filtered["Revenue"].sum()
orders = filtered["Invoice"].nunique()
quantity = filtered["Quantity"].sum()
customers = filtered["Customer ID"].nunique()
weekly_kpi = filtered.set_index("InvoiceDate").resample("W-MON")["Revenue"].sum().tail(8).tolist()

with st.container(horizontal=True):
    st.metric("Total pendapatan", money(revenue), border=True, chart_data=weekly_kpi, chart_type="area")
    st.metric("Total pesanan", f"{orders:,}", border=True)
    st.metric("Unit terjual", f"{quantity:,}", border=True)
    st.metric("Pelanggan unik", f"{customers:,}", border=True)

st.caption("Ringkasan aktif berdasarkan negara dan rentang tanggal yang dipilih.")

left, right = st.columns([1.65, 1])
with left:
    with st.container(border=True):
        st.subheader("Tren pendapatan", icon=":material/show_chart:")
        trend = filtered.set_index("InvoiceDate").resample("W-MON")["Revenue"].sum().reset_index()
        trend.columns = ["Minggu", "Pendapatan"]
        fig = px.line(trend, x="Minggu", y="Pendapatan", markers=True)
        fig.update_traces(line_color="#4F5963", line_width=3)
        fig.update_layout(height=350, margin=dict(l=10, r=10, t=25, b=10), plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, width="stretch", alt="Tren pendapatan mingguan dalam periode yang dipilih")

with right:
    with st.container(border=True):
        st.subheader("Pendapatan berdasarkan negara", icon=":material/public:")
        country = (filtered.groupby("Country", as_index=False)["Revenue"].sum()
                   .sort_values("Revenue", ascending=True).tail(12))
        fig = px.bar(country, x="Revenue", y="Country", orientation="h", labels={"Revenue":"Pendapatan (£)", "Country":"Negara"})
        fig.update_traces(marker_color="#0F9D8A")
        fig.update_layout(height=350, margin=dict(l=10, r=10, t=25, b=10), plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, width="stretch", alt="Pendapatan terbesar terkonsentrasi pada negara teratas")

col_a, col_b = st.columns(2)
with col_a:
    with st.container(border=True):
        st.subheader("15 produk teratas", icon=":material/inventory_2:")
        products = (filtered.groupby(["StockCode", "Description"], as_index=False)
                    .agg(Pendapatan=("Revenue", "sum"), Unit=("Quantity", "sum"))
                    .sort_values("Pendapatan", ascending=False).head(15).sort_values("Pendapatan"))
        products["Produk"] = products["StockCode"].astype(str) + " · " + products["Description"].str.slice(0, 38)
        fig = px.bar(products, x="Pendapatan", y="Produk", orientation="h", hover_data=["Unit"])
        fig.update_traces(marker_color="#98A2A8")
        fig.update_layout(height=470, margin=dict(l=10, r=10, t=25, b=10), plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, width="stretch", alt="Produk dengan pendapatan tertinggi ditampilkan dalam urutan menaik")

with col_b:
    with st.container(border=True):
        st.subheader("Pendapatan bulanan", icon=":material/calendar_month:")
        monthly = (filtered.assign(Bulan=filtered["InvoiceDate"].dt.to_period("M").astype(str))
                   .groupby("Bulan", as_index=False)["Revenue"].sum()
                   .rename(columns={"Revenue":"Pendapatan"}))
        fig = px.bar(monthly, x="Bulan", y="Pendapatan")
        fig.update_traces(marker_color="#7E8991")
        fig.update_layout(height=470, margin=dict(l=10, r=10, t=25, b=10), plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, width="stretch", alt="Pendapatan bulanan membantu menunjukkan tren musiman")

with st.container(border=True):
    st.subheader("Forecast pendapatan • 12 minggu ke depan", icon=":material/insights:")
    st.caption("Holt-Winters aditif: trend aditif dan seasonality 4 minggu.")

    if len(weekly) <= 16:
        st.warning("Data mingguan terlalu sedikit untuk evaluasi dan forecasting yang stabil.")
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

            metric_a, metric_b, metric_c = st.columns(3)
            metric_a.metric("MAPE • tes 12 minggu", f"{mape:.2f}%", border=True)
            metric_b.metric("MAE • tes 12 minggu", money(mae), border=True)
            metric_c.metric("Horizon forecast", "12 minggu", border=True)

            fig = go.Figure()
            hist = weekly.tail(40)
            fig.add_trace(go.Scatter(x=hist["tanggal"], y=hist["revenue"], mode="lines", name="Aktual historis", line=dict(color="#4F5963", width=3)))
            fig.add_trace(go.Scatter(x=future_dates, y=forecast_values.values, mode="lines+markers", name="Forecast", line=dict(color="#8A949A", width=3, dash="dash")))
            fig.add_trace(go.Scatter(
                x=list(future_dates) + list(future_dates[::-1]),
                y=list(np.maximum(0, forecast_values.values - 1.96 * resid_std)) + list((forecast_values.values + 1.96 * resid_std)[::-1]),
                fill="toself", fillcolor="rgba(138,148,154,0.16)", line=dict(color="rgba(255,255,255,0)"), name="Rentang ±1.96 SD"
            ))
            fig.update_layout(height=390, margin=dict(l=10, r=10, t=25, b=10), plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", yaxis_title="Pendapatan (£)", xaxis_title="Minggu")
            st.plotly_chart(fig, width="stretch", alt="Forecast pendapatan 12 minggu beserta rentang estimasi")

            forecast_table = pd.DataFrame({
                "Tanggal": future_dates,
                "Forecast (£)": forecast_values.values,
                "Batas bawah (£)": np.maximum(0, forecast_values.values - 1.96 * resid_std),
                "Batas atas (£)": forecast_values.values + 1.96 * resid_std,
            })
            st.dataframe(forecast_table.style.format({"Forecast (£)":"£{:,.2f}", "Batas bawah (£)":"£{:,.2f}", "Batas atas (£)":"£{:,.2f}"}), width="stretch", hide_index=True, alt="Tabel forecast pendapatan dua belas minggu ke depan")
        except Exception as exc:
            st.error(f"Model forecasting gagal dijalankan: {exc}")

with st.expander("Detail transaksi", icon=":material/table_rows:"):
    st.dataframe(
        filtered[["Invoice", "InvoiceDate", "StockCode", "Description", "Quantity", "Price", "Revenue", "Country"]].head(500),
        width="stretch", hide_index=True,
        alt="500 baris teratas transaksi yang sudah disaring"
    )

st.caption(f"Data setelah cleaning: {len(clean):,} baris • Periode: {clean['InvoiceDate'].min():%d %b %Y} – {clean['InvoiceDate'].max():%d %b %Y}")
