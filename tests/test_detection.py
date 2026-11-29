import pytest

from src.detection.face_detector import detect_faces


def test_detect_faces_rejects_unreadable_image():
    """Check that an unreadable image raises a clear error."""

    with pytest.raises(ValueError, match="Could not read image"):
        detect_faces("nonexistent_image.jpg", detector=None)
