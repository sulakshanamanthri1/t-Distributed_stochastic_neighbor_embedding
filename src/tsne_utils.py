import seaborn as sns
import joblib
import matplotlib.pyplot as plt
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.manifold import TSNE


def load_data():
    return sns.load_dataset("penguins")


def preprocess_data(df):

    df = df.dropna()

    features = [
        "bill_length_mm",
        "bill_depth_mm",
        "flipper_length_mm",
        "body_mass_g"
    ]

    X = df[features]

    scaler = StandardScaler()

    X_scaled = scaler.fit_transform(X)

    return X_scaled, df


def train_and_save_model():

    model = TSNE(
        n_components=2,
        perplexity=30,
        random_state=42
    )

    joblib.dump(
        model,
        "models/tsne_model.pkl"
    )


def load_model():

    return joblib.load(
        "models/tsne_model.pkl"
    )


def transform_data(model, X_scaled):

    embeddings = model.fit_transform(X_scaled)

    df_tsne = pd.DataFrame(
        embeddings,
        columns=["tSNE_1", "tSNE_2"]
    )

    return df_tsne


def plot_tsne(df_tsne):

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.scatter(
        df_tsne["tSNE_1"],
        df_tsne["tSNE_2"]
    )

    ax.set_title("t-SNE Visualization")
    ax.set_xlabel("tSNE Component 1")
    ax.set_ylabel("tSNE Component 2")

    return fig