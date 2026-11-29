import numpy as np

from src.clustering.face_clusterer import FaceClusterer
from src.detection.face_detector import create_detector, detect_faces
from src.embeddings.face_embedder import FaceEmbedder


class FaceGroupingPipeline:
    """Coordinate face detection, embedding extraction and clustering."""

    def __init__(self):
        self.detector = create_detector()
        self.embedder = FaceEmbedder()
        self.clusterer = FaceClusterer(eps=0.4, min_samples=1)

    def process_images(self, image_paths):
        """Process images and group detected faces."""

        faces = []
        embeddings = []

        for image_path in image_paths:

            boxes, image_rgb = detect_faces(image_path, self.detector)

            if boxes is None:
                continue

            height, width = image_rgb.shape[:2]

            for face_index, box in enumerate(boxes):

                x1, y1, x2, y2 = map(int, box)

                # Keep coordinates within image boundaries
                x1 = max(0, x1)
                y1 = max(0, y1)
                x2 = min(width, x2)
                y2 = min(height, y2)

                if x2 <= x1 or y2 <= y1:
                    continue

                face_image = image_rgb[y1:y2, x1:x2]

                if face_image.size == 0:
                    continue

                embedding = self.embedder.get_embedding(face_image)

                embeddings.append(embedding)

                faces.append(
                    {
                        "image_path": str(image_path),
                        "face_index": face_index,
                        "box": (x1, y1, x2, y2),
                    }
                )

        if not embeddings:
            return []

        labels = self.clusterer.cluster_faces(np.asarray(embeddings))

        for face, embedding, label in zip(faces, embeddings, labels):
            face["embedding"] = embedding
            face["cluster_id"] = int(label)

        return faces
