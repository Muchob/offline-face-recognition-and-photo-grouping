
# Research Problem Statement

## Background

Automated face recognition systems can identify and group individuals across collections of photographs using facial feature representations and clustering algorithms.

Offline face grouping offers privacy advantages because photographs can be processed locally without requiring continuous cloud connectivity or transferring personal images to external services.

However, reliable face grouping remains challenging when photographs contain variations in lighting, facial pose, image resolution, blur, occlusion and other environmental conditions.

## Problem Statement

The existing project uses MTCNN for face detection, InceptionResnetV1 for facial feature extraction and DBSCAN for grouping face embeddings.

Although this provides a functional starting point, the implementation currently uses fixed clustering parameters and does not systematically account for variations in face image quality or environmental conditions.

Consequently, the reliability and efficiency of face grouping across diverse photographic conditions remain to be investigated.

## Research Gap to Investigate

The research will investigate whether adaptive clustering and quality-aware processing can improve the reliability of offline face grouping while maintaining computational efficiency and local data privacy.

The existence and extent of this research gap must be established through a systematic literature review.

## Proposed Research Direction

Develop and evaluate an adaptive, robust and computationally efficient offline face grouping approach.

The investigation will focus on:

1. Adaptive face embedding clustering.
2. Robustness under variations in image quality and facial appearance.
3. Efficient local processing.
4. Privacy-preserving operation without cloud-based image processing.

## Expected Contribution

The intended contribution is an experimentally evaluated approach to offline face grouping, supported by a working prototype and comparisons against established baseline methods.

The exact algorithmic contribution will be refined after reviewing existing research.

## Scope

The initial investigation will use software-based experiments and publicly available or appropriately consented datasets.

A physical device or cloud infrastructure will not be required for the initial prototype.
