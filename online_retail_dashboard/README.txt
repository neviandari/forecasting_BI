ONLINE RETAIL BI DASHBOARD

Cara menjalankan:
1. Install Python 3.10 atau lebih baru.
2. Ekstrak folder dashboard.
3. Letakkan file online_retail_II.csv di folder yang sama dengan app.py.
   Alternatif: jalankan aplikasi lalu upload CSV melalui sidebar.
4. Buka Terminal / Command Prompt di folder tersebut.
5. Jalankan:
   python -m venv .venv
   .venv\\Scripts\\activate        (Windows)
   source .venv/bin/activate       (macOS/Linux)
   pip install -r requirements.txt
   streamlit run app.py
6. Browser akan membuka dashboard. Jika tidak, buka alamat lokal yang muncul di terminal,
   biasanya http://localhost:8501.

Dashboard mengikuti pipeline notebook:
- Cleaning: hapus Description kosong, invoice pembatalan (awalan C), Quantity <= 0, Price <= 0.
- Revenue = Quantity * Price.
- Agregasi negara, produk, bulanan, mingguan.
- Forecast Holt-Winters aditif, seasonal_periods=4, horizon 12 minggu.
- Evaluasi model pada 12 minggu terakhir dengan MAE dan MAPE.

Catatan:
File CSV tidak disertakan di dalam ZIP karena ukurannya besar. Gunakan file CSV yang Anda upload.
