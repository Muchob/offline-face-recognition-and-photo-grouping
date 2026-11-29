import numpy as np
from sklearn.cluster import DBSCAN


class FaceClusterer:
    """Group facial embeddings using DBSCAN."""

    def __init__(self, eps=0.4, min_samples=1):
        self.eps = eps
        self.min_samples = min_samples

    def cluster_faces(self, embeddings):
        """
        Cluster facial embeddings using cosine distance.

        Args:
            embeddings: List or array of facial embeddings.

        Returns:
            Cluster labels for each embedding.
        """
        if len(embeddings) == 0:
            return np.array([], dtype=int)

        embeddings = np.asarray(embeddings)

        clustering = DBSCAN(eps=self.eps, min_samples=self.min_samples, metric="cosine")

        return clustering.fit_predict(embeddings)
