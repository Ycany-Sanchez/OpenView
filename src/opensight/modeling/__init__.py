"""Model training, persistence, and uncertainty-gated inference."""

from opensight.modeling.infer import LoadedModel, analyze_image_path, load_trained_model
from opensight.modeling.train import compare_algorithms, train_model

__all__ = [
    "LoadedModel",
    "analyze_image_path",
    "compare_algorithms",
    "load_trained_model",
    "train_model",
]
