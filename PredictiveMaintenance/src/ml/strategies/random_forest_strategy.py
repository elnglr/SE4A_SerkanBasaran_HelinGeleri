"""Random Forest classification strategy."""

from src.ml.strategies.sklearn_strategy import SklearnFileStrategy


class RandomForestStrategy(SklearnFileStrategy):
    name = "RandomForest"
    default_model_file = "random_forest.joblib"
