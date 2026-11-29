
# Research Methodology

## 1. Research Design

This research will use an experimental approach involving the design, implementation and evaluation of an adaptive offline face grouping method.

The proposed approach will be compared against the existing baseline implementation.

## 2. Baseline Establishment

The existing implementation will serve as the baseline:

- MTCNN face detection.
- InceptionResnetV1 face embeddings.
- VGGFace2 pretrained weights.
- DBSCAN clustering.
- Cosine distance.
- CPU inference.

## 3. Dataset Preparation

Use an appropriate publicly available face dataset or a properly consented image collection.

Prepare experimental subsets representing different photographic conditions.

Potential variations include:

- Lighting.
- Facial pose.
- Blur.
- Resolution.
- Occlusion.

Document dataset provenance, licensing and usage restrictions.

## 4. Baseline Evaluation

Measure the existing implementation before introducing improvements.

Record:

- Detection performance.
- Clustering performance.
- Precision.
- Recall.
- F1-score.
- Processing time.
- Memory consumption.

## 5. Proposed Method Development

Investigate improvements in stages:

### Stage A: Image Quality Assessment

Investigate methods for estimating image quality and identifying potentially unreliable face images.

### Stage B: Adaptive Clustering

Investigate methods for adjusting clustering decisions based on embedding characteristics and image quality.

### Stage C: Robustness Improvements

Evaluate strategies for reducing the effects of photographic variations.

### Stage D: Computational Efficiency

Investigate methods for reducing processing time and memory requirements while maintaining grouping quality.

## 6. Experimental Comparison

Compare the baseline and proposed approaches using the same evaluation data and consistent experimental conditions.

Where possible, conduct ablation experiments to determine the contribution of individual improvements.

## 7. Evaluation Metrics

### Grouping Performance
- Precision.
- Recall.
- F1-score.
- Adjusted Rand Index.
- Normalized Mutual Information.

### Computational Performance
- Processing time.
- Peak memory consumption.
- Number of images processed per unit of time.

### Robustness
- Performance across different image-quality conditions.
- Performance degradation under controlled image variations.

## 8. Privacy Considerations

Process images locally where possible.

Avoid unnecessary transmission or retention of biometric information.

Use datasets with appropriate permissions and document privacy limitations.

## 9. Reproducibility

Record:

- Dataset version.
- Model configuration.
- Clustering parameters.
- Software dependencies.
- Experimental settings.
- Random seeds where applicable.
- Hardware specifications.

## 10. Research Integrity

All improvements must be supported by experimental evidence.

No performance improvements or originality claims will be made before appropriate evaluation and literature review.
