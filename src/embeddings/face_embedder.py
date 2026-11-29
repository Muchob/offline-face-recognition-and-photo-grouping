import numpy as np
import torch
from facenet_pytorch import InceptionResnetV1
from PIL import Image
from torchvision import transforms

DEVICE = torch.device("cpu")


class FaceEmbedder:
    """Extract facial embeddings using pretrained FaceNet."""

    def __init__(self):
        self.model = InceptionResnetV1(pretrained="vggface2").eval().to(DEVICE)

        self.transform = transforms.Compose(
            [transforms.Resize((160, 160)), transforms.ToTensor()]
        )

    def get_embedding(self, face_image):
        """
        Convert an RGB face image into a 512-dimensional embedding.
        """
        face = Image.fromarray(face_image)
        face_tensor = self.transform(face).unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            embedding = self.model(face_tensor)

        return embedding.cpu().numpy().flatten()
