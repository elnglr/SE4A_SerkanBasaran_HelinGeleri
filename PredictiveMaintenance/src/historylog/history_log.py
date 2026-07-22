"""
HistoryLog: an additional Concrete Observer of the MLEngine (RASD FR-14).

It subscribes to the MLEngine like the AlertManager and the Dashboard, and
persists every ClassificationResult (the reading plus and predicted failure mode) to 
history.csb file. 
Because it is just one more Observer, adding it needs no change to the
publishers, which is exactly the extensibility the Observer pattern gives us
(RASD NFR-4). 

*The history is what keeps the record complete if the dashboard is offline for a while 
(RASD Scenario S4).*
"""

import os
import csv

from src.core.interfaces import Observer
from src.core.events import ClassificationResult
from src.paths import HISTORY_LOG


class HistoryLog(Observer):

    # Point at the CSV path and create it with a header row if it doesnt exist yet.
    def __init__(self, path=HISTORY_LOG):
        self._path = path
        os.makedirs(os.path.dirname(self._path), exist_ok=True)
        if not os.path.exists(self._path):
            with open(self._path, "w", newline="") as f:
                csv.writer(f).writerow(
                    ["udi", "timestamp", "mode", "is_anomaly", "air_temp",
                     "process_temp", "rotational_speed", "torque", "tool_wear"])

    # Observer callback from MLEngine: append every classification result as one row to history.csv.
    def update(self, event):
        if not isinstance(event, ClassificationResult):
            return
        b = event.bundle
        with open(self._path, "a", newline="") as f:
            csv.writer(f).writerow(
                [b.udi, event.timestamp.isoformat(), event.mode.name,
                 int(event.is_anomaly), b.air_temp, b.process_temp,
                 b.rotational_speed, b.torque, b.tool_wear])
