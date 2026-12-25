import json
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Prediksi Retur Pesanan", layout="wide")


@st.cache_resource
def load_model():
    return joblib.load("model_return_rf.joblib")


@st.cache_data
def load_meta():
    with open("feature_meta.json") as f:
        return json.load(f)


model = load_model()
meta = load_meta()
order = meta["feature_order"]
num_f = meta["num_features"]
cat_f = meta["cat_features"]

DESC = {
    "support_contact_count": "Berapa kali pelanggan menghubungi layanan dukungan",
    "order_amount_hike_pct": "Persentase kenaikan nilai pesanan",
    "survey_satisfaction_score": "Skor kepuasan pelanggan dari survei (1-10)",
    "customer_rating": "Rating pelanggan terhadap pesanan (1-5)",
    "customer_city": "Kota pelanggan",
    "product_weight_kg": "Berat produk (kg)",
    "customer_segment": "Segmen pelanggan",
    "order_priority": "Tingkat prioritas pesanan",
    "delivery_status": "Status pengiriman pesanan",
    "package_size": "Ukuran paket",
    "product_category": "Kategori produk",
    "account_age_months": "Usia akun pelanggan (bulan)",
    "order_value_band": "Rentang nilai pesanan",
    "payment_method": "Metode pembayaran",
    "promised_delivery_days": "Estimasi lama pengiriman yang dijanjikan (hari)",
    "warehouse_processing_hours": "Lama pemrosesan di gudang (jam)",
    "shipping_method": "Metode pengiriman",
    "delivery_attempts": "Jumlah percobaan pengiriman",
    "locker_distance_km": "Jarak pelanggan ke loker (km)",
    "preferred_contact_channel": "Saluran komunikasi pilihan pelanggan",
    "estimated_monthly_spend_usd": "Estimasi pengeluaran bulanan pelanggan (USD)",
    "order_month": "Bulan pemesanan",
    "order_dayofweek": "Hari pemesanan",
}
INT_FEATURES = {"account_age_months", "promised_delivery_days", "delivery_attempts",
                "support_contact_count", "customer_rating"}
KEY_FEATURES = ["support_contact_count", "order_amount_hike_pct",
                "survey_satisfaction_score", "customer_rating"]
DAYS = ["Senin", "Selasa", "Rabu", "Kamis", "Jumat", "Sabtu", "Minggu"]


def make_input(col):
    label = col.replace("_", " ").title()
    help_ = DESC.get(col)
    if col in cat_f:
        return st.selectbox(label, cat_f[col], help=help_)
    m = num_f[col]
    if col == "order_month":
        idx = min(max(int(m["median"]) - 1, 0), 11)
        return st.selectbox(label, list(range(1, 13)), index=idx, help=help_)
    if col == "order_dayofweek":
        idx = min(max(int(m["median"]), 0), 6)
        return st.selectbox(label, list(range(7)), index=idx,
                            format_func=lambda i: DAYS[i], help=help_)
    if col in INT_FEATURES:
        return st.number_input(label, min_value=int(m["min"]), max_value=int(m["max"]),
                               value=int(round(m["median"])), step=1, help=help_)
    return st.number_input(label, min_value=float(m["min"]), max_value=float(m["max"]),
                           value=float(m["median"]), step=0.1, help=help_)


st.title("Prediksi Pengajuan Retur Pesanan E-Commerce")
st.caption("Model: Random Forest (hasil hyperparameter tuning) | Bimbingan Karir Data Science")

tab1, tab2, tab3 = st.tabs(["Prediksi", "Performa 9 Model", "Faktor Utama"])

with tab1:
    st.subheader("Masukkan data pesanan")
    values = {}

    st.markdown("**Fitur utama** (paling berpengaruh pada prediksi)")
    cols = st.columns(len(KEY_FEATURES))
    for c, f in zip(cols, KEY_FEATURES):
        with c:
            values[f] = make_input(f)

    with st.expander("Fitur lainnya", expanded=False):
        others = [f for f in order if f not in KEY_FEATURES]
        cols = st.columns(3)
        for i, f in enumerate(others):
            with cols[i % 3]:
                values[f] = make_input(f)

    if st.button("Prediksi", type="primary"):
        X_new = pd.DataFrame([values])[order]
        proba = float(model.predict_proba(X_new)[0, 1])
        pred = int(proba >= 0.5)

        st.divider()
        c1, c2 = st.columns(2)
        c1.metric("Probabilitas diajukan retur", f"{proba * 100:.1f}%")
        c2.metric("Prediksi", "Retur" if pred else "Tidak retur")
        st.progress(min(max(proba, 0.0), 1.0))
        if pred:
            st.error("Pesanan ini **berpotensi diajukan retur**. Pertimbangkan tindak lanjut proaktif, "
                     "misalnya menghubungi pelanggan atau memeriksa kualitas pengiriman.")
        else:
            st.success("Pesanan ini **kemungkinan besar tidak diajukan retur**.")

with tab2:
    st.subheader("Perbandingan 9 model (3 kategori x 3 skenario)")
    st.dataframe(pd.read_csv("hasil_9_model.csv"), use_container_width=True, hide_index=True)
    st.info("Model dipilih berdasarkan F1-score dan keseimbangan recall-precision pada skenario Tuning. "
            "Skor skenario Direct sengaja tidak dipakai karena terindikasi data leakage.")

with tab3:
    st.subheader("Feature importance (Random Forest)")
    imp = pd.read_csv("feature_importance.csv", index_col=0)
    st.bar_chart(imp)
    st.markdown("Jumlah kontak ke layanan dukungan adalah faktor paling dominan, "
                "diikuti kenaikan nilai pesanan dan skor kepuasan pelanggan.")