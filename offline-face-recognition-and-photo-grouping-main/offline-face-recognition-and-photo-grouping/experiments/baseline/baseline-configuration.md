
# Baseline Experiment Configuration

## Experiment ID
BASELINE-001

## Objective
Establish the performance of the original offline face grouping implementation before introducing research improvements.

## Model Configuration
- Face detection: MTCNN
- Face embedding: InceptionResnetV1
- Pretrained weights: VGGFace2
- Embedding dimension: 512
- Processing device: CPU

## Clustering Configuration
- Algorithm: DBSCAN
- Distance metric: Cosine
- Epsilon: 0.4
- Minimum samples: 1

## Input
A collection of JPG, JPEG and PNG images.

## Evaluation Status
Not yet evaluated.

## Metrics to Collect
- Face detection success rate.
- Clustering quality.
- Precision.
- Recall.
- F1-score.
- Processing time.
- Memory consumption.

## Notes
No performance values should be entered until experiments have actually been conducted.
