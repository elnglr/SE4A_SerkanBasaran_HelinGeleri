"""
The Classes are the "Event" payloads mentioned in the Design Document:
    - SensorBundle : published by the DataStreamer
    - ClassificationResult : published by the MLEngine
    - StreamEnded: published when the dataset is exhausted
"""

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum


class FailureMode(Enum):
    # All 6 failure modes that are assigned to sensors.
    NORMAL = 0
    TWF = 1   # Tool Wear Failure
    HDF = 2   # Heat Dissipation Failure
    PWF = 3   # Power Failure
    OSF = 4   # Overstrain Failure
    RNF = 5   # Random Failure

    @property
    def label(self):
        names = {
            "NORMAL": "Normal operation",
            "TWF": "Tool Wear Failure",
            "HDF": "Heat Dissipation Failure",
            "PWF": "Power Failure",
            "OSF": "Overstrain Failure",
            "RNF": "Random Failure",
        }
        return names[self.name]


class Severity(Enum):
    LOW = 1
    MEDIUM = 2
    HIGH = 3


class StreamState(Enum):
    # The states of the data-stream.
    STOPPED = 0     # initial state, nothing is being published
    STREAMING = 1   # publishing one bundle every 'delay' seconds
    PAUSED = 2      # temporarily halted, keeps its position
    ENDED = 3       # final state, the last record has been published


# Which severity we attach to each failure mode..
SEVERITY_BY_MODE = {
    FailureMode.HDF: Severity.HIGH,
    FailureMode.PWF: Severity.HIGH,
    FailureMode.OSF: Severity.MEDIUM,
    FailureMode.TWF: Severity.MEDIUM,
    FailureMode.RNF: Severity.LOW,
}


@dataclass
class SensorBundle:
    # One row of sensor data, i.e. one reading from every sensor at one instant.
    # DataStreamer publishes this to its observers.
    
    udi: int
    product_id: str
    machine_type: str          # "L", "M" or "H"
    air_temp: float            # Air temperature [K]
    process_temp: float        # Process temperature [K]
    rotational_speed: float    # Rotational speed [rpm]
    torque: float              # Torque [Nm]
    tool_wear: float           # Tool wear [min]
    timestamp: datetime = field(default_factory=datetime.now)

    def values(self):
        # Return the values related to the data used inside alerts and the UI.
        return {
            "air_temp": self.air_temp,
            "process_temp": self.process_temp,
            "rotational_speed": self.rotational_speed,
            "torque": self.torque,
            "tool_wear": self.tool_wear,
        }


@dataclass
class ClassificationResult:
    # The output of the MLEngine: failure mode in addition to bundle.
    # MLEngine publishes this to the AlertManager and the Dashboard.

    bundle: SensorBundle
    mode: FailureMode
    timestamp: datetime = field(default_factory=datetime.now)

    @property
    def is_anomaly(self):
        return self.mode != FailureMode.NORMAL


@dataclass
class Alert:
    # Result notification by AlertManager.
    id: int
    timestamp: datetime
    mode: FailureMode
    severity: Severity
    values: dict
    acknowledged: bool = False
    ack_user: str = None
    ack_time: datetime = None


@dataclass
class StreamEnded:
    # Ultimate event once the DataStreamer reaches the end.
    total_published: int
