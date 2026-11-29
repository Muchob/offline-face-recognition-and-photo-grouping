
# Baseline Implementation

## Overview

This directory documents the original implementation of the offline face recognition and photo grouping application.

The baseline uses face detection, deep face embeddings and density-based clustering to group detected faces.

## Existing Technologies

- Python
- OpenCV
- PyTorch
- facenet-pytorch
- MTCNN
- InceptionResnetV1
- VGGFace2 pretrained weights
- Scikit-learn
- DBSCAN
- Tkinter
- Pillow

## Existing Pipeline

1. Load images from the uploads directory.
2. Detect faces using MTCNN.
3. Extract face bounding boxes.
4. Crop detected faces.
5. Generate face embeddings using InceptionResnetV1.
6. Cluster embeddings using DBSCAN with cosine distance.
7. Ask the user to assign names to detected identity clusters.
8. Save cropped faces into identity-specific folders.

## Baseline Configuration

| Parameter | Value |
|---|---|
| Device | CPU |
| Face detector | MTCNN |
| Embedding model | InceptionResnetV1 |
| Pretrained weights | VGGFace2 |
| Embedding size | 512 |
| Clustering algorithm | DBSCAN |
| Distance metric | Cosine |
| Epsilon | 0.4 |
| Minimum samples | 1 |
| Face image size | 160 × 160 |

## Research Status

This implementation is the original baseline.

It has not yet been experimentally evaluated against the proposed adaptive clustering, robustness or efficiency improvements.

Future experiments will compare new methods against this baseline.

## Known Limitations to Investigate

- Face alignment and preprocessing.
- Sensitivity to image quality and variations in pose.
- Clustering threshold selection.
- Processing time and memory consumption.
- Behaviour on larger image collections.
