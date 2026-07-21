"""
Class for strategies that wrap a trained model saved with joblib.

All three concrete strategies (Random Forest, Decision Tree, XGBoost) load a
model file and predict the same way. Each concrete class sets its name and default model file.
"""

import os
import joblib

from src.core.interfaces import PredictionStrategy
from src.core.events import FailureMode
from src.preprocessing import bundle_to_features
from src.paths import MODEL_DIR


class SklearnFileStrategy(PredictionStrategy):
    # Loads a model and uses it to classify a SensorBundle 

    name = "sklearn"
    default_model_file = None

    def __init__(self, model_dir=MODEL_DIR, model_file=None):
        path = os.path.join(model_dir, model_file or self.default_model_file)
        if not os.path.exists(path):
            raise FileNotFoundError(
                "Model file not found: %s. Run train.py first." % path
            )
        self.model = joblib.load(path)

    # Predicts the failure mode for a given sensor bundle
    def predict(self, bundle):
        features = bundle_to_features(bundle)
        predicted_class = int(self.model.predict(features)[0])
        return FailureMode(predicted_class)
