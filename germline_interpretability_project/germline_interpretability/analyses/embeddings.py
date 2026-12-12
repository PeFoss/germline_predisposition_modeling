"""Cluster patient representations in higher dimensions and visualize both UMAP and t-SNE."""

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import normalize
from ..data.features import presence_matrix
from ..utils.io import write_json
from .enrichment import token_enrichment


def discover_clusters(representations, settings):
    values = np.asarray(representations, dtype=np.float64)
    n = len(values)
    if n < 4 or np.max(np.std(values, axis=0)) < 1e-10:
        return (
            {"cluster": np.zeros(n, dtype=int), "umap": np.zeros((n, 2)), "tsne": np.zeros((n, 2))},
            {
                "status": "insufficient_or_constant_representations",
                "n_patients": n,
                "n_clusters": 1,
            },
            {},
        )
    normalized = normalize(values, norm="l2")
    if np.max(np.std(normalized, axis=0)) < 1e-10:
        return (
            {"cluster": np.zeros(n, dtype=int), "umap": np.zeros((n, 2)), "tsne": np.zeros((n, 2))},
            {"status": "constant_after_normalization", "n_patients": n, "n_clusters": 1},
            {},
        )
    pca = PCA(
        n_components=min(settings.pca_components, n - 1, values.shape[1]),
        random_state=settings.seed,
    )
    reduced = pca.fit_transform(normalized)
    distinct = len(np.unique(np.round(reduced, decimals=10), axis=0))
    clusters = min(settings.clusters, n - 1, distinct)
    labels = KMeans(n_clusters=max(1, clusters), random_state=settings.seed, n_init=10).fit_predict(
        reduced
    )
    from umap import UMAP

    umap = UMAP(
        n_components=2,
        n_neighbors=min(15, n - 1),
        min_dist=0.1,
        metric="euclidean",
        init="random" if n <= 10 else "spectral",
        random_state=settings.seed,
        n_jobs=1,
    ).fit_transform(reduced)
    tsne = TSNE(
        n_components=2,
        perplexity=min(30.0, max(1.0, (n - 1) / 3)),
        learning_rate="auto",
        max_iter=settings.tsne_iterations,
        init="pca",
        random_state=settings.seed,
        n_jobs=1,
    ).fit_transform(reduced)
    unique = np.unique(labels)
    silhouette = float(silhouette_score(reduced, labels)) if 1 < len(unique) < n else None
    metadata = {
        "status": "completed",
        "n_patients": n,
        "n_clusters": int(len(unique)),
        "representation": settings.representation,
        "cluster_space": "PCA of L2-normalized final representation",
        "pca_components": int(reduced.shape[1]),
        "pca_explained_variance_ratio_sum": float(pca.explained_variance_ratio_.sum()),
        "silhouette_score": silhouette,
        "umap_neighbors": min(15, n - 1),
        "tsne_perplexity": min(30.0, max(1.0, (n - 1) / 3)),
        "interpretation": "KMeans partitions in representation space; UMAP/t-SNE are visualizations, not the clustering space.",
    }
    return (
        {"cluster": labels, "umap": umap, "tsne": tsne},
        metadata,
        {
            "pca_components": pca.components_,
            "pca_mean": pca.mean_,
            "pca_explained_variance_ratio": pca.explained_variance_ratio_,
        },
    )


def analyze_embeddings(records, predictions, representations, features, settings, folder):
    coordinates, metadata, pca = discover_clusters(
        representations[settings.representation], settings
    )
    frame = predictions.copy()
    frame["latent_cluster"] = coordinates["cluster"]
    for name in ("umap", "tsne"):
        frame[name + "_1"] = coordinates[name][:, 0]
        frame[name + "_2"] = coordinates[name][:, 1]
    frame.to_csv(folder / "representation_clusters.csv", index=False)
    write_json(folder / "representation_metadata.json", metadata)
    np.savez_compressed(folder / "representation_projection_parameters.npz", **pca)
    presence = presence_matrix(records, features.medrep_row)
    enrichment = token_enrichment(presence, features.medrep_row, frame.latent_cluster.to_numpy())
    enrichment = enrichment.merge(features, on="medrep_row", how="left")
    enrichment.to_csv(folder / "latent_cluster_token_enrichment.csv", index=False)
    cluster_summary = (
        frame.groupby("latent_cluster")
        .agg(
            n_patients=("subject_id", "size"),
            mean_probability=("probability", "mean"),
            predicted_positive_fraction=("predicted_positive", "mean"),
            label_positive_fraction=("label", "mean"),
        )
        .reset_index()
    )
    cluster_summary.to_csv(folder / "latent_cluster_summary.csv", index=False)
    return frame, enrichment, metadata
