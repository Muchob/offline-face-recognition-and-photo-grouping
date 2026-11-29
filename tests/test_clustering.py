import numpy as np

from src.clustering.face_clusterer import FaceClusterer


def test_cluster_faces_returns_labels():
    """Check that DBSCAN returns one label per embedding."""

    embeddings = np.array([[1.0, 0.0, 0.0], [0.99, 0.01, 0.0], [0.0, 1.0, 0.0]])

    clusterer = FaceClusterer(eps=0.1, min_samples=1)

    labels = clusterer.cluster_faces(embeddings)

    assert len(labels) == len(embeddings)


def test_cluster_faces_handles_empty_input():
    """Check that empty input returns an empty array."""

    clusterer = FaceClusterer()

    labels = clusterer.cluster_faces([])

    assert len(labels) == 0
