"""
MLEngine
It plays three roles:
    - Observer: it subscribes to the DataStreamer and receives SensorBundles.
    - Context (Strategy pattern): it provides the actual prediction to the
      active PredictionStrategy, which can be swapped at runtime.
    - Subject (Observer pattern): after classifying, it publishes a
      ClassificationResult to its own observers (AlertManager and Dashboard).
"""

from src.core.interfaces import Subject, Observer, PredictionStrategy
from src.core.events import SensorBundle, ClassificationResult, StreamEnded


class MLEngine(Subject, Observer):

    def __init__(self, strategy):
        Subject.__init__(self)
        self._strategy = strategy
    
    
    # Set the active strategy for prediction. 
    # This allows swapping the prediction algorithm at runtime (Strategy pattern).
    @property
    def active_strategy_name(self):
        return self._strategy.name

    def set_strategy(self, strategy):
        # Swap the prediction algorithm at runtime (Strategy pattern)
        if not isinstance(strategy, PredictionStrategy):
            raise TypeError("strategy must be a PredictionStrategy")
        self._strategy = strategy

    def classify(self, bundle):
        # Perform classification using the active strategy.
        return self._strategy.predict(bundle)

    def update(self, event):
        # Receive an event from the DataStreamer
        
        if isinstance(event, SensorBundle):
            mode = self.classify(event)
            result = ClassificationResult(bundle=event, mode=mode)
            self.notify_observers(result)

        elif isinstance(event, StreamEnded):
            # Forward the end-of-stream signal.
            self.notify_observers(event)
