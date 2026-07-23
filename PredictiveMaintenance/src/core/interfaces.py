"""
The interfaces that define the two design patterns used by the system:

1- Observer pattern (streaming and alerts):
    - Observer: anything that wants to be notified of events.
    - Subject:  keeps a list of observers and notifies them (1-to-N, push mode).
      DataStreamer and the MLEngine can simply inherit attach/detach/notify.

2-Strategy pattern (prediction):
    - PredictionStrategy: the interchangeable classification algorithm.
      The MLEngine depends only on this interface,
      which is what lets us swap models at runtime (Open/Closed Principle).
"""

from abc import ABC, abstractmethod


class Observer(ABC):
    # Receives events from a Subject.

    @abstractmethod
    def update(self, event):
        # Called by a Subject whenever it creates a new event.
        raise NotImplementedError


class Subject:
    # Keeps a list of observers and notifies them (push mode).

    def __init__(self):
        self._observers = []


        # Counts observers that raised during notify. Non-zero means nothing
        # crashed.
        self.observer_failures = 0

    def attach(self, observer):
        if observer not in self._observers:
            self._observers.append(observer)

    def detach(self, observer):
        if observer in self._observers:
            self._observers.remove(observer)

    def notify_observers(self, event):
        # Iterate over a copy so an observer may subscribe/unsubscribe.
        for observer in list(self._observers):
            

            # This is what makes RASD NFR-5 true in the code - 
            # A Crush or Failing on Dashboard must not be able to stop the stream, the AlertManager or
            # the HistoryLog. The failure is reported.
            # Dashboard and the upstream pipeline are decoupled.
            try:
                observer.update(event)

            except Exception as exc:
                self.observer_failures +=1
                print("[observer error] %s.update() raised %s: %s"
                      % (type(observer).__name__, type(exc).__name__, exc),
                      file=sys.stderr)                

# Interface for prediction algorithms.
class PredictionStrategy(ABC):
    # Single-method contract: predict(bundle) -> FailureMode. MLEngine only
    # calls this, so any concrete strategy is swappable
    # at runtime regardless of what model or library backs it.

    name = "abstract"

    @abstractmethod
    def predict(self, bundle):
        # Take a SensorBundle -> return a FailureMode.
        raise NotImplementedError
