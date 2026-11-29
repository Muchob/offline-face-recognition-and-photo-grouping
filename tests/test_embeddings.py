import numpy as np

from src.embeddings.face_embedder import FaceEmbedder


def test_embedding_has_512_dimensions():
    """Check that FaceNet produces a 512-dimensional embedding."""

    embedder = FaceEmbedder()

    face_image = np.zeros((160, 160, 3), dtype=np.uint8)

    embedding = embedder.get_embedding(face_image)

    assert embedding.shape == (512,)
