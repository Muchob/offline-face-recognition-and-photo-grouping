import cv2
import torch
from facenet_pytorch import MTCNN

# Use CPU processing
DEVICE = torch.device("cpu")


def create_detector():
    """Create and return an MTCNN face detector."""
    return MTCNN(keep_all=True, device=DEVICE)


def detect_faces(image_path, detector):
    """
    Detect faces in an image.

    Returns:
        boxes: Coordinates of detected faces.
        image: Original image in RGB format.
    """
    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError(f"Could not read image: {image_path}")

    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    boxes, probabilities = detector.detect(image_rgb)

    return boxes, image_rgb
