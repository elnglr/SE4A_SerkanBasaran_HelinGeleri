"""XGBoost classification strategy."""

from src.ml.strategies.sklearn_strategy import SklearnFileStrategy


class XGBoostStrategy(SklearnFileStrategy):
    name = "XGBoost"
    default_model_file = "xgboost.joblib"
