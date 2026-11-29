
# Experimental Design

## 1. Purpose

This document defines the experiments required to evaluate the existing offline face grouping implementation and proposed improvements.

## 2. Experimental Groups

### Experiment A: Baseline
Use the original MTCNN, InceptionResnetV1 and DBSCAN implementation.

### Experiment B: Adaptive Clustering
Investigate adaptive clustering methods and compare them against fixed-parameter DBSCAN.

### Experiment C: Image Quality and Robustness
Investigate how image quality assessment and controlled image variations affect grouping performance.

### Experiment D: Computational Efficiency
Compare processing time and memory consumption across the baseline and proposed approaches.

## 3. Experimental Conditions

Where appropriate, evaluate:

- Normal photographic conditions.
- Low lighting.
- Different facial poses.
- Blurred images.
- Reduced image resolution.
- Partial facial occlusion.

Keep the evaluation data consistent across comparable experiments.

## 4. Evaluation Metrics

| Category | Metrics |
|---|---|
| Clustering | ARI, NMI |
| Classification-style evaluation | Precision, recall, F1-score |
| Detection | Precision, recall |
| Efficiency | Processing time, memory consumption |
| Robustness | Performance across image conditions |

## 5. Ablation Studies

Evaluate individual components separately to determine whether each contributes measurable improvements.

Potential ablations:

- Fixed versus adaptive clustering.
- Quality-aware versus quality-unaware processing.
- Different embedding models.
- Different preprocessing strategies.

## 6. Result Recording

Record each experiment using a unique identifier.

For each experiment, document:

- Experiment ID.
- Date.
- Dataset.
- Method and configuration.
- Evaluation metrics.
- Hardware and software environment.
- Observations.
- Limitations.

## 7. Current Status

No experiments have been completed under this research protocol yet.

The baseline must first be made reproducible and evaluated before comparisons can begin.
