"""Interpretability settings and the two cancer-trained baseline locations."""

from dataclasses import dataclass

BASELINE_NAME = "baseline__conditions_drugs__survey__train_cancer__no_projection"
MODEL_PERIODS = ("full_history", "pre_malignancy")
METHODS = ("attention", "loo", "ig", "feature_consensus", "embeddings", "temporal", "modality_attention")


@dataclass
class AnalysisSettings:
    sample_size: int = 1000
    top_k: int = 1000
    plot_top: int = 20
    consensus_top: int = 50
    seed: int = 42
    split: str = "validation"
    batch_size: int = 8
    loo_batch_size: int = 8
    ig_steps: int = 64
    ig_batch_size: int = 4
    ig_atol: float = 0.001
    ig_rtol: float = 0.05
    prediction_threshold: float = 0.5
    clusters: int = 4
    pca_components: int = 50
    representation: str = "backbone_mean"
    tsne_iterations: int = 1000
    time_bin_days: int = 30
    bootstrap_repetitions: int = 2000
    genes: tuple[str, ...] = ()
    methods: tuple[str, ...] = METHODS
