from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# --- KONFIGURASI HALAMAN ---
st.set_page_config(
    page_title="Skincare Recommender | Real Reviews, Not Hype",
    page_icon="🧴",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- KONSTANTA ASPEK ---
ASPECT_LABELS = {
    "breakouts": "Anti-Breakouts",
    "hydration": "Hydration",
    "texture": "Texture & Feel",
    "irritation": "Gentleness (Low Irritation)",
    "scent": "Scent",
    "price": "Value for Money",
}

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "processed" / "skincare_recommender_ready.parquet"


@st.cache_data
def load_data(path: Path) -> pd.DataFrame:
    df = pd.read_parquet(path)
    return df


def to_list(val) -> list:
    """Konversi aman kolom list/ndarray dari Parquet ke list Python."""
    if val is None:
        return []
    if isinstance(val, np.ndarray):
        return [x for x in val.tolist() if isinstance(x, str) and x.strip()]
    if isinstance(val, list):
        return [x for x in val if isinstance(x, str) and x.strip()]
    return []


def plot_aspect_bar(row: pd.Series, selected_aspects: list[str]) -> go.Figure:
    aspects = list(ASPECT_LABELS.keys())
    labels = [ASPECT_LABELS[a] for a in aspects]
    scores = [float(row[f"score_{a}"]) for a in aspects]
    colors = ["#2B59C3" if a in selected_aspects else "#CBD5E1" for a in aspects]

    fig = go.Figure(
        go.Bar(
            x=scores,
            y=labels,
            orientation="h",
            marker_color=colors,
            text=[f"{s:+.2f}" for s in scores],
            textposition="outside",
        )
    )
    fig.add_vline(x=0, line_width=1, line_color="#64748B")
    fig.update_layout(
        height=230,
        margin=dict(l=10, r=35, t=10, b=10),
        xaxis=dict(range=[-1.0, 1.15], title="Bayesian Sentiment Score"),
        yaxis=dict(autorange="reversed"),
        template="plotly_white",
        showlegend=False,
    )
    return fig


# --- LOAD DATA ---
if not DATA_PATH.exists():
    st.error(f"File data tidak ditemukan di: `{DATA_PATH}`.\nPastikan `skincare_recommender_ready.parquet` sudah ditaruh di folder `data/processed/`.")
    st.stop()

df = load_data(DATA_PATH)

# --- SIDEBAR FILTER ---
st.sidebar.title("🔍 Filter Profil Kulit")
st.sidebar.caption("Rekomendasi dihitung dari sentimen review organik sesuai tipe kulitmu.")

skin_types = sorted(df["skin_type"].dropna().unique().tolist())
selected_skin = st.sidebar.selectbox("Tipe Kulit", skin_types, index=skin_types.index("Oily") if "Oily" in skin_types else 0)

categories = ["All Categories"] + sorted(df["secondary_category"].dropna().unique().tolist())
selected_cat = st.sidebar.selectbox("Kategori Produk", categories, index=1 if "Moisturizers" in categories else 0)

selected_priorities = st.sidebar.multiselect(
    "Aspek Prioritas (pilih 1–3)",
    options=list(ASPECT_LABELS.keys()),
    default=["breakouts", "texture"],
    format_func=lambda x: ASPECT_LABELS[x],
)

if not selected_priorities:
    st.sidebar.warning("Pilih minimal 1 aspek prioritas.")
    selected_priorities = ["hydration"]

max_price_data = int(np.ceil(df["price_usd"].max()))
max_price = st.sidebar.slider("Maksimal Harga (USD)", min_value=10, max_value=min(max_price_data, 300), value=80, step=5)

min_reviews = st.sidebar.slider("Minimal Review di Tipe Kulit Ini", min_value=5, max_value=100, value=15, step=5)

organic_only_mode = st.sidebar.toggle("Prioritaskan Review Organik (≥ 80%)", value=True)
top_k = st.sidebar.slider("Jumlah Rekomendasi", min_value=3, max_value=10, value=5)

# --- HEADER UTAMA ---
st.title("🧴 Skincare Recommender: Real Reviews, Not Hype")
st.markdown(
    "Menemukan produk skincare berdasarkan **pengalaman nyata reviewer bertipe kulit sama** "
    "menggunakan *Aspect-Based Sentiment Analysis (RoBERTa)* dan *BERTopic* — bukan sekadar rating bintang atau produk viral."
)

tab_rec, tab_eval = st.tabs(["✨ Rekomendasi Produk", "📊 Kenapa Bukan Rating Biasa? (Model & Evaluasi)"])

# ==============================================================================
# TAB 1: REKOMENDASI PRODUK
# ==============================================================================
with tab_rec:
    filtered = df[
        (df["skin_type"] == selected_skin)
        & (df["price_usd"] <= max_price)
        & (df["review_count_cohort"] >= min_reviews)
    ].copy()

    if selected_cat != "All Categories":
        filtered = filtered[filtered["secondary_category"] == selected_cat]

    if organic_only_mode:
        filtered = filtered[filtered["organic_review_ratio"] >= 0.80]

    if filtered.empty:
        st.warning("Tidak ada produk yang cocok dengan kombinasi filter saat ini. Coba naikkan batas harga atau turunkan minimal review.")
    else:
        score_cols = [f"score_{a}" for a in selected_priorities]
        filtered["match_score"] = filtered[score_cols].mean(axis=1)
        top_recs = filtered.sort_values("match_score", ascending=False).head(top_k)

        st.caption(
            f"Menampilkan **{len(top_recs)}** dari **{len(filtered):,}** produk kandidat untuk kulit **{selected_skin}** "
            f"| Prioritas: **{', '.join(ASPECT_LABELS[p] for p in selected_priorities)}**"
        )

        for rank, (_, row) in enumerate(top_recs.iterrows(), 1):
            with st.container(border=True):
                col_info, col_chart = st.columns([1.35, 1.0], gap="large")

                with col_info:
                    st.subheader(f"#{rank} {row['brand_name']} — {row['product_name']}")

                    m1, m2, m3, m4 = st.columns(4)
                    m1.metric("Match Score", f"{row['match_score']:+.2f}")
                    m2.metric("Harga", f"${row['price_usd']:.0f}")
                    m3.metric("Rating Cohort", f"⭐ {row['avg_rating_cohort']:.2f}")
                    m4.metric("Review Organik", f"{row['organic_review_ratio']*100:.0f}%", help=f"Total {row['review_count_cohort']} review dari kulit {selected_skin}")

                    concerns = to_list(row["top_concerns"])
                    if concerns:
                        tags_md = " ".join([f"`{c}`" for c in concerns])
                        st.markdown(f"**Tema Utama Review:** {tags_md}")

                    pos_snips = to_list(row["top_pos_snippets"])
                    neg_snips = to_list(row["top_neg_snippets"])

                    if pos_snips:
                        st.markdown("**Kata Reviewer (Positif):**")
                        for s in pos_snips[:2]:
                            st.success(f'"{s}"')

                    if neg_snips:
                        st.markdown("**Catatan / Peringatan:**")
                        st.warning(f'"{neg_snips[0]}"')

                with col_chart:
                    st.markdown("**Profil Sentimen 6 Aspek** *(biru = prioritasmu)*")
                    st.plotly_chart(plot_aspect_bar(row, selected_priorities), use_container_width=True, key=f"chart_{row['product_id']}_{rank}")

# ==============================================================================
# TAB 2: EVALUASI & AUDIT BIAS
# ==============================================================================
with tab_eval:
    st.subheader("Bukti Kuantitatif: Kenapa Rating Bintang & Popularitas Tidak Cukup")

    k1, k2, k3 = st.columns(3)
    k1.metric("NDCG@10 vs Popularitas", "0.9090", "+21.5% lebih akurat")
    k2.metric("Diversitas Rekomendasi", "29 produk unik", "2.6x lebih beragam")
    k3.metric("Bias Review Gratis", "4.4x lebih jarang", "beri bintang 1–2 dibanding organik")

    eval_data = pd.DataFrame(
        [
            {"Metode": "Popularity Baseline", "Mean Test Sentiment@10": 0.4619, "NDCG@10": 0.7480, "Produk Unik (maks 40)": 11},
            {"Metode": "Global Rating Baseline", "Mean Test Sentiment@10": 0.6005, "NDCG@10": 0.8499, "Produk Unik (maks 40)": 21},
            {"Metode": "Skin-Type ABSA (Model Ini)", "Mean Test Sentiment@10": 0.6775, "NDCG@10": 0.9090, "Produk Unik (maks 40)": 29},
        ]
    )

    c_left, c_right = st.columns([1.2, 1.0])
    with c_left:
        fig_eval = px.bar(
            eval_data.melt(id_vars="Metode", value_vars=["Mean Test Sentiment@10", "NDCG@10"], var_name="Metrik", value_name="Skor"),
            x="Metode",
            y="Skor",
            color="Metrik",
            barmode="group",
            text_auto=".3f",
            color_discrete_sequence=["#94A3B8", "#2B59C3"],
            title="Evaluasi Holdout 80/20 (Review Organik per Tipe Kulit)",
        )
        fig_eval.update_layout(template="plotly_white", yaxis=dict(range=[0, 1.05]), legend=dict(orientation="h", y=1.12))
        st.plotly_chart(fig_eval, use_container_width=True)

    with c_right:
        st.markdown("**Ringkasan Hasil Evaluasi**")
        st.dataframe(eval_data, hide_index=True, use_container_width=True)
        st.info(
            "Evaluasi dilakukan dengan memisahkan 80% data latih dan 20% data uji pada review organik "
            "sebelum agregasi skor (bebas *data leakage*). Model berbasis aspek & tipe kulit unggul konsisten "
            "di kualitas ranking sekaligus menghindari bias produk viral."
        )

    st.divider()
    st.subheader(f"🚨 Detektor 'Trending Trap' untuk Kulit {selected_skin}")
    st.caption("Produk dengan rating cohort tinggi (≥ 4.2) dan banyak review, namun punya skor sentimen breakout atau iritasi terendah.")

    traps = (
        df[(df["skin_type"] == selected_skin) & (df["avg_rating_cohort"] >= 4.2) & (df["review_count_cohort"] >= 30)]
        .assign(min_risk_score=lambda d: d[["score_breakouts", "score_irritation"]].min(axis=1))
        .sort_values("min_risk_score", ascending=True)
        .head(8)[
            ["brand_name", "product_name", "secondary_category", "price_usd", "avg_rating_cohort", "score_breakouts", "score_irritation", "review_count_cohort"]
        ]
    )
    st.dataframe(traps, hide_index=True, use_container_width=True)