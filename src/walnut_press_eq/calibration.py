"""Convenience facade for line calibration governance.

The implementation lives in :mod:`walnut_press_eq.line_calibration`; this module
re-exports its public contracts under the short top-level path and a few
historical aliases so callers can import the governor under either name.
"""

from __future__ import annotations

from .line_calibration.contracts import (
    CALIBRATION_STATUS_EMPTY,
    CALIBRATION_STATUS_LINE_READY,
    CALIBRATION_STATUS_PROVISIONAL,
    CalibrationGateConfig,
    CalibrationReadiness,
    LineCalibrationState,
)
from .line_calibration.service import CalibrationBundle, LineCalibrationService, load_gate_config

# Descriptive aliases.
CalibrationGovernor = LineCalibrationService
CalibrationManager = LineCalibrationService
LineCalibrationGovernor = LineCalibrationService
CalibrationService = LineCalibrationService
CalibrationState = LineCalibrationState
CalibrationDecision = CalibrationReadiness
CalibrationGate = CalibrationGateConfig

__all__ = [
    "CALIBRATION_STATUS_EMPTY",
    "CALIBRATION_STATUS_LINE_READY",
    "CALIBRATION_STATUS_PROVISIONAL",
    "CalibrationBundle",
    "CalibrationGate",
    "CalibrationGateConfig",
    "CalibrationDecision",
    "CalibrationGovernor",
    "CalibrationManager",
    "CalibrationReadiness",
    "CalibrationService",
    "CalibrationState",
    "LineCalibrationGovernor",
    "LineCalibrationService",
    "LineCalibrationState",
    "load_gate_config",
]
