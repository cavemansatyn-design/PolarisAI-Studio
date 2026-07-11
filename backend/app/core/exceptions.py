"""Custom exception hierarchy for Polaris AI Studio."""

from typing import Any


class PolarisError(Exception):
    """Base exception for all Polaris errors."""

    def __init__(self, message: str, details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = details or {}


class NotFoundError(PolarisError):
    """Resource not found."""


class ValidationError(PolarisError):
    """Input validation failed."""


class DatasetError(PolarisError):
    """Dataset processing error."""


class TrainingError(PolarisError):
    """Model training error."""


class DeploymentError(PolarisError):
    """Model deployment error."""


class BenchmarkError(PolarisError):
    """Benchmark computation error."""


class ReportError(PolarisError):
    """Report generation error."""
