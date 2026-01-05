import streamlit as st
import math
import random
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

# =====================================================
# SESSION STATE
# =====================================================
for key in ["locked","df","labels","clusters","centroids","data_2d","centroids_2d"]:
    if key not in st.session_state:
        st.session_state[key] = None if key != "locked" else False

# =====================================================
# KONFIGURASI HALAMAN
# =====================================================
st.set_page_config(
    page_title="Prototipe Segmentasi Anak Putus Sekolah",
    layout="wide"
)

st.title("📊 Prototipe Segmentasi Anak Putus Sekolah")
st.markdown(
    "Aplikasi web interaktif untuk melakukan segmentasi anak putus sekolah "
    "menggunakan algoritma **K-Means Clustering**."
)
st.divider()

# =====================================================
# SIDEBAR
# =====================================================
st.sidebar.header("⚙️ Pengaturan")
uploaded_file = st.sidebar.file_uploader("Upload Dataset CSV", type=["csv"])

K = st.sidebar.slider(
    "Jumlah Cluster (K)",
    min_value=2,
    max_value=8,
    value=4,
    disabled=st.session_state.locked
)

MAX_ITER = 100
if st.session_state.locked:
    st.sidebar.warning("🔒 Hasil klaster sudah dikunci")

# =====================================================
# FUNGSI K-MEANS
# =====================================================
def euclidean(a, b):
    return math.sqrt(sum((a[i] - b[i]) ** 2 for i in range(len(a))))

def init_centroids(data, k):
    return [data[i][:] for i in random.sample(range(len(data)), k)]

def assign_clusters(data, centroids):
    clusters = [[] for _ in centroids]
    labels = []
    for idx, point in enumerate(data):
        dists = [euclidean(point, c) for c in centroids]
        cidx = dists.index(min(dists))
        clusters[cidx].append((idx+1, point))
        labels.append(cidx)
    return clusters, labels

def compute_centroids(clusters, dim):
    return [
        [sum(p[1][i] for p in c)/len(c) if c else 0 for i in range(dim)]
        for c in clusters
    ]

# =====================================================
# KATEGORI KERENTANAN
# =====================================================
def kategori_kerentanan(skor):
    if skor >= 0.60:
        return "Sangat Tinggi (Sangat Rentan)"
    elif skor >= 0.40:
        return "Tinggi (Rentan)"
    elif skor >= 0.30:
        return "Rendah (Sedikit Lebih Baik)"
    else:
        return "Sangat Rendah (Lebih Baik)"

# =====================================================
# DESKRIPSI CLUSTER (NARASI FINAL TESIS)
# =====================================================
def deskripsi_cluster(cluster_idx, skor):
    data = {
        1: {
            "Karakteristik": """• Pendidikan: nilai normalisasi tinggi (pendidikan orang tua rendah)
• Pekerjaan: cukup stabil
• Penghasilan: cukup untuk kebutuhan dasar
• Anggota keluarga: jumlah tanggungan sedang
• Tempat tinggal: cukup layak""",
            "Tingkat": "Rendah (Sedikit Lebih Baik)",
            "Penyebab": """• Pendidikan orang tua rendah
• Motivasi pendidikan keluarga belum kuat
• Kurangnya keterlibatan dalam kegiatan sekolah""",
            "Solusi": """• Program motivasi & bimbingan belajar
• Edukasi orang tua
• Penguatan peran wali kelas & guru BK
• Akses kegiatan ekstrakurikuler"""
        },
        2: {
            "Karakteristik": """• Pendidikan: rendah
• Pekerjaan: tidak stabil
• Penghasilan: rendah
• Anggota keluarga: relatif besar
• Tempat tinggal: tidak layak huni""",
            "Tingkat": "Sangat Tinggi (Sangat Rentan)",
            "Penyebab": """• Pendapatan tidak stabil
• Beban ekonomi keluarga tinggi
• Anak berpotensi bekerja membantu ekonomi""",
            "Solusi": """• Bantuan sosial prioritas (PKH, Beasiswa)
• Program RTLH
• Pendampingan keluarga intensif
• Pemberdayaan ekonomi
• Konseling pendidikan"""
        },
        3: {
            "Karakteristik": """• Pendidikan: rendah
• Pekerjaan: tidak stabil
• Penghasilan: rendah
• Anggota keluarga: relatif besar
• Tempat tinggal: layak namun tidak optimal""",
            "Tingkat": "Tinggi (Rentan)",
            "Penyebab": """• Ketidakstabilan pendapatan
• Pendidikan orang tua rendah
• Tekanan ekonomi keluarga""",
            "Solusi": """• Bantuan finansial
• Pelatihan keterampilan orang tua
• Home visit & monitoring sekolah"""
        },
        4: {
            "Karakteristik": """• Pendidikan: sangat rendah (orang tua relatif lebih baik)
• Pekerjaan: relatif stabil
• Penghasilan: cukup
• Anggota keluarga: sedang
• Tempat tinggal: cukup layak""",
            "Tingkat": "Sangat Rendah (Lebih Baik)",
            "Penyebab": """• Motivasi belajar menurun
• Kurangnya pengawasan
• Perubahan ekonomi mendadak""",
            "Solusi": """• Monitoring berkala
• Konseling & motivasi belajar
• Parenting education
• Penguatan ketahanan keluarga"""
        }
    }

    d = data[cluster_idx]
    return {
        "Karakteristik": d["Karakteristik"],
        "Tingkat Kerentanan": f"Skor {skor:.2f} → {d['Tingkat']}",
        "Penyebab": d["Penyebab"],
        "Solusi": d["Solusi"]
    }

# =====================================================
# LOAD & PROSES DATA
# =====================================================
if uploaded_file is not None:
    df_raw = pd.read_csv(uploaded_file, header=None)
    dataset = df_raw.apply(pd.to_numeric, errors="coerce").dropna().values.tolist()

    if len(dataset) == 0:
        st.error("❌ Dataset tidak valid")
        st.stop()

    df = pd.DataFrame(dataset)
    st.success(f"📁 Dataset dimuat: {len(df)} data")

    if not st.session_state.locked and st.button("🚀 Proses K-Means"):
        random.seed(42)
        centroids = init_centroids(dataset, K)

        for _ in range(MAX_ITER):
            clusters, labels = assign_clusters(dataset, centroids)
            new_centroids = compute_centroids(clusters, len(dataset[0]))
            if centroids == new_centroids:
                break
            centroids = new_centroids

        pca = PCA(n_components=2)
        st.session_state.data_2d = pca.fit_transform(dataset)
        st.session_state.centroids_2d = pca.transform(centroids)

        st.session_state.df = df
        st.session_state.labels = labels
        st.session_state.locked = True

# =====================================================
# HASIL & VISUALISASI
# =====================================================
if st.session_state.locked:
    df = st.session_state.df
    labels = st.session_state.labels
    hasil = df.copy()
    hasil["Cluster"] = [l+1 for l in labels]

    st.subheader("📊 Bar Chart Skor Kerentanan")
    scores = [hasil[hasil["Cluster"]==i].drop(columns="Cluster").values.mean() for i in range(1, K+1)]

    fig_bar, ax = plt.subplots()
    ax.bar(range(1,K+1), scores)
    ax.set_xlabel("Cluster")
    ax.set_ylabel("Skor Kerentanan")
    st.pyplot(fig_bar)

    cluster_idx = st.selectbox("Pilih Cluster:", range(1,K+1))
    df_cluster = hasil[hasil["Cluster"]==cluster_idx]
    skor = df_cluster.drop(columns="Cluster").values.mean()
    deskripsi = deskripsi_cluster(cluster_idx, skor)

    st.subheader("📈 PCA Scatter Plot (Highlight Cluster Terpilih)")
    fig_pca, ax = plt.subplots()
    for i in range(K):
        pts = st.session_state.data_2d[[j for j in range(len(labels)) if labels[j]==i]]
        ax.scatter(pts[:,0], pts[:,1], alpha=0.15 if i+1!=cluster_idx else 1, s=60 if i+1!=cluster_idx else 120)
    ax.scatter(st.session_state.centroids_2d[:,0], st.session_state.centroids_2d[:,1],
               marker="*", s=350, c="black")
    st.pyplot(fig_pca)

    st.subheader("📋 Anggota Cluster")
    st.dataframe(df_cluster.reset_index(drop=True), height=400)

    st.subheader("🧬 Karakteristik Cluster")
    st.markdown(deskripsi["Karakteristik"])
    st.subheader("⚠️ Tingkat Kerentanan")
    st.markdown(deskripsi["Tingkat Kerentanan"])
    st.subheader("⚠️ Penyebab Potensial Anak Putus Sekolah")
    st.markdown(deskripsi["Penyebab"])
    st.subheader("💡 Solusi dan Rekomendasi Kebijakan")
    st.markdown(deskripsi["Solusi"])
