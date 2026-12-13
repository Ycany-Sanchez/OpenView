"""Domain-specific exceptions with actionable error messages."""


class OpenSightError(Exception):
    """Base error for OpenSight operations."""


class ConfigurationError(OpenSightError):
    """Raised when configuration files are missing or contain invalid values."""


class MissingDataError(OpenSightError):
    """Raised when required dataset directories, label CSVs, or image files are absent."""


class UnsupportedFileError(OpenSightError):
    """Raised when a file uses an unsupported image extension or format."""


class UnreadableImageError(OpenSightError):
    """Raised when OpenCV cannot decode an image file or the image is empty/corrupt."""


class QualityCheckError(OpenSightError):
    """Raised when an image fails OpenCV retinal image-quality validation."""


class ModelNotTrainedError(OpenSightError):
    """Raised when inference or evaluation is requested before training artifacts exist."""
