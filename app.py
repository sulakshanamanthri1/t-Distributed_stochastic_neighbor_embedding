import streamlit as st

from src.tsne_utils import (
    load_data,
    preprocess_data,
    transform_data,
    plot_tsne
)

st.set_page_config(
    page_title="t-SNE Visualization",
    layout="wide"
)

st.title("📍 t-SNE (t-Distributed Stochastic Neighbor Embedding)")

st.markdown(
    """
    This application demonstrates dimensionality reduction
    using t-SNE on the Seaborn Penguins dataset.
    """
)

# Load Dataset
df = load_data()

st.subheader("Dataset Preview")

st.dataframe(df.head())

# Preprocessing
X_scaled, df_clean = preprocess_data(df)

# t-SNE Transformation
df_tsne = transform_data(X_scaled)

# Visualization
st.subheader("t-SNE Visualization")

fig = plot_tsne(df_tsne)

st.pyplot(fig)

# Reduced Dataset
st.subheader("Transformed Dataset")

st.dataframe(df_tsne.head())

# Shape Comparison
st.subheader("Dimensionality Reduction Summary")

col1, col2 = st.columns(2)

with col1:
    st.metric(
        "Original Dimensions",
        X_scaled.shape[1]
    )

with col2:
    st.metric(
        "Reduced Dimensions",
        df_tsne.shape[1]
    )

# Statistics
st.subheader("Dataset Statistics")

st.write("Original Shape:", X_scaled.shape)

st.write("Reduced Shape:", df_tsne.shape)

# Full Reduced Data
st.subheader("t-SNE Coordinates")

st.dataframe(df_tsne)