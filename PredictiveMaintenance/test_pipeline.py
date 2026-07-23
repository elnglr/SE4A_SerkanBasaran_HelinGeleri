"""
Unit and integration tests are done here considering components and their integrated behavior check.

Run from anywhere:
    python tests/test_pipeline.py
or
    python -m pytest tests/test_pipeline.py -q
"""


import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pandas as pd

from src.core.interfaces import PredictionStrategy, Subject, Observer
from src.core.events import (
    SensorBundle, ClassificationResult, StreamEnded, FailureMode,
)
from src.ml.ml_engine import MLEngine
from src.alerting.alert_manager import AlertManager
from src.ui.dashboard import Dashboard
from src.preprocessing import build_target, build_features, FEATURE_COLUMNS


# Fake strategies: the pipeline can be tested
class FakeAlwaysHDF(PredictionStrategy):
    name = "FakeHDF"

    def predict(self, bundle):
        return FailureMode.HDF

class FakeAlwaysNormal(PredictionStrategy):
    name = "FakeNormal"

    def predict(self, bundle):
        return FailureMode.NORMAL

def make_bundle(udi=1):
    return SensorBundle(udi=udi, product_id="L1", machine_type="L",
                        air_temp=300.0, process_temp=310.0,
                        rotational_speed=1500.0, torque=40.0, tool_wear=100.0)


# Subscribe to a subject and collect whatever it publishes.
class Collector(Observer):

    def __init__(self):
        self.events = []

    def update(self, event):
        self.events.append(event)


############################ Observer pattern ############################
def test_observer_attach_and_detach():
    """attach() starts delivery, detach() stops it, at runtime"""
    # Expected: the observer(collector) gets the first event and NOT the second one due to be detached.
    # The proof is that the list stays ['first'] after the second publish - if
    # detach() did nothing, the second event would have been appended too.

    s = Subject()
    c = Collector()

    s.attach(c)
    s.notify_observers("first")
    show("sent 'first' while attached", "received %s" % c.events)

    s.detach(c)
    s.notify_observers("second")
    show("sent 'second' after detach", "received %s  (unchanged)" % c.events)

    assert c.events == ["first"]


def test_crashing_observer_does_not_stop_the_others():
    """A subscriber that crashes must not take the others down"""
    # Expected: the healthy observer still gets all 3 events, and the 3 crashes
    # are counted due to Crashing.update() raising RuntimeError

    # Without the per-observer try/except Subject.notify_observers() the exception would escape, 
    # and kill the streaming  loop, and the healthy observer would receive nothing at all.
    class Crashing(Observer):
        def update(self, event):
            raise RuntimeError("dashboard rendering blew up")

    s = Subject()
    healthy = Collector()
    s.attach(Crashing())
    s.attach(healthy)

    for i in range(3):
        s.notify_observers(i)    # must not raise

    show("events published", 3)
    show("healthy observer received", healthy.events)
    show("crashes counted", s.observer_failures)

    assert healthy.events == [0, 1, 2]
    assert s.observer_failures == 3



############################ ML_ENGINE ############################
def test_engine_classifies_and_publishes():
    """A SensorBundle input becomes a ClassificationResult."""
    
    # This does not check whether the machine learning is good or not. The strategy
    # is faked so that we already know the answer in advance (always HDF). What
    # MLEngine takes a bundle, asks the strategy, wrap the answer in a ClassificationResult.
    # Expected: the HDF we planted in the strategy comes back out,inside a ClassificationResult. 
    engine = MLEngine(FakeAlwaysHDF())
    c = Collector()
    engine.attach(c)

    engine.update(make_bundle())

    show("fake strategy always answers", "HDF  (planted, so we know the answer)")
    show("results the engine published", len(c.events))
    show("event type published", type(c.events[0]).__name__)
    show("mode that reached the observer", c.events[0].mode.name)
    show("flagged as an anomaly", c.events[0].is_anomaly)

    assert len(c.events) == 1
    assert isinstance(c.events[0], ClassificationResult)
    assert c.events[0].mode == FailureMode.HDF




def test_strategy_can_be_switched_at_runtime():
    """set_strategy() changes the prediction without restarting"""
    # Expected: same input bundle, but NORMAL before the switch and HDF after it.
    # Why: this is the Strategy pattern doing its work, If both results were the
    # same, the engine would be ignoring the new strategy.
    engine = MLEngine(FakeAlwaysNormal())
    c = Collector()
    engine.attach(c)

    engine.update(make_bundle())
    show("strategy in use", engine.active_strategy_name)
    show("mode predicted", c.events[0].mode.name)

    engine.set_strategy(FakeAlwaysHDF())     # change the strategy 
    engine.update(make_bundle())
    show("strategy after the switch", engine.active_strategy_name)
    show("mode predicted now", c.events[1].mode.name)

    assert c.events[0].mode == FailureMode.NORMAL
    assert c.events[1].mode == FailureMode.HDF


############################ ALERT MANAGER ############################
def test_alert_raised_only_for_anomalies():
    """Anomalies raise an alert, NORMAL readings stay silent"""
    # Expected: 0 alerts after the NORMAL reading, then 1 after the HDF one.
    # Why: a manager that alerted on everything would also pass ,a test that only checked the anomaly case.
    
    alerts = AlertManager(log_path=None)     
    engine = MLEngine(FakeAlwaysNormal())
    engine.attach(alerts)

    engine.update(make_bundle())
    show("after a NORMAL reading", "%d alerts" % len(alerts.get_active_alerts()))
    assert len(alerts.get_active_alerts()) == 0

    engine.set_strategy(FakeAlwaysHDF())
    engine.update(make_bundle(udi=7))
    active = alerts.get_active_alerts()
    show("after an HDF reading", "%d alerts" % len(active))
    show("alert mode / severity", "%s / %s" % (active[0].mode.name,active[0].severity.name))

    assert len(active) == 1
    assert active[0].mode == FailureMode.HDF


def test_acknowledge_one_and_all():
    """Acknowledging clears the active set but keeps in the alert history."""
    # Expected: 3 alerts -> acknowledge one -> 2 active -> acknowledge_all() -> 0 active -> 3 alert logs
    # Why: acknowledging means "seen", not "deleted".

    alerts = AlertManager(log_path=None)
    engine = MLEngine(FakeAlwaysHDF())
    engine.attach(alerts)
    for i in range(3):
        engine.update(make_bundle(udi=i))

    show("active alerts raised", len(alerts.get_active_alerts()))

    first = alerts.get_active_alerts()[0]
    alerts.acknowledge(first.id, user="op")
    show("after acknowledging one", len(alerts.get_active_alerts()))
    assert len(alerts.get_active_alerts()) == 2

    n = alerts.acknowledge_all(user="op")
    show("acknowledge_all() cleared", n)
    show("active alerts left", len(alerts.get_active_alerts()))
    show("still exist in the log file", len(alerts.get_log()))

    assert n == 2
    assert len(alerts.get_active_alerts()) == 0
    assert len(alerts.get_log()) == 3
    assert all(a.acknowledged for a in alerts.get_log())



############################  DASHBOARD ############################
def test_dashboard_crash_does_not_break_the_pipeline():
    """A crashing Dashboard must not stop the stream or the AlertManager."""

    # Expected: all 3 readings still reach the AlertManager and become alerts,
    # while the Dashboard fails 3 times.

    class BrokenDashboard(Dashboard):
        def update(self, event):
            raise RuntimeError("dashboard blew up")

    alerts = AlertManager(log_path=None)
    engine = MLEngine(FakeAlwaysHDF())
    engine.attach(BrokenDashboard(alert_manager=alerts))   # attached first, so
    engine.attach(alerts)                                  # it fails before this

    for i in range(3):
        engine.update(make_bundle(udi=i))     # must not raise

    show("readings pushed through", 3)
    show("times the Dashboard crashed", engine.observer_failures)
    show("alerts the AlertManager built", len(alerts.get_log()))

    assert engine.observer_failures == 3      # the Dashboard died
    assert len(alerts.get_log()) == 3         # and alerts carried on


############################  RUN ALL TESTS ############################

ALL_TESTS = [
    test_observer_attach_and_detach,
    test_dashboard_crash_does_not_break_the_pipeline,
    test_engine_classifies_and_publishes,
    test_strategy_can_be_switched_at_runtime,
    test_alert_raised_only_for_anomalies,
    test_acknowledge_one_and_all,
    test_dashboard_tracks_status_and_end_of_stream,
    test_target_and_feature_building,
]

if __name__ == "__main__":
    for test in ALL_TESTS:
        print("*" * 72)
        print(test.__name__)
        print(test.__doc__.strip())
        print("")
        test()
        print("PASSED")
    print("*" * 72)
