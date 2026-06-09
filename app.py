import streamlit as st

from src.tsne_utils import (
    load_data,
    preprocess_data,
    load_model,
    transform_data,
    plot_tsne
)

st.set_page_config(
    page_title="t-SNE Visualization",
    layout="wide"
)

st.title("📍 t-SNE Dimensionality Reduction")

st.markdown(
    """
    This application demonstrates
    t-Distributed Stochastic Neighbor Embedding (t-SNE)
    on the Penguins dataset.
    """
)

# Dataset
df = load_data()

st.subheader("Dataset Preview")

st.dataframe(df.head())

# Preprocessing
X_scaled, df_clean = preprocess_data(df)

# Load Model
model = load_model()

# Transform
df_tsne = transform_data(
    model,
    X_scaled
)

# Visualization
st.subheader("t-SNE Visualization")

fig = plot_tsne(df_tsne)

st.pyplot(fig)

# Reduced Dataset
st.subheader("Reduced Dataset")

st.dataframe(df_tsne.head())

# Shape Comparison
st.subheader("Dimensionality Reduction Summary")

st.write(
    f"Original Dimensions: {X_scaled.shape[1]}"
)

st.write(
    f"Reduced Dimensions: {df_tsne.shape[1]}"
)

# Scatter Data
st.subheader("t-SNE Coordinates")

st.dataframe(df_tsne)