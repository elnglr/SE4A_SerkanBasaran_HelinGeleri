"""Decision Tree classification strategy."""

from src.ml.strategies.sklearn_strategy import SklearnFileStrategy


class DecisionTreeStrategy(SklearnFileStrategy):
    name = "DecisionTree"
    default_model_file = "decision_tree.joblib"
