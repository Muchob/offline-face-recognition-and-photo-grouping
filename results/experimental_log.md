# Face Grouping Experimental Log

## Environment
Google Colab, Python, PyTorch, FaceNet dependencies,
scikit-learn and NumPy.

## E001: Initial DBSCAN test
Synthetic random embeddings. min_samples=1.
Exploratory pipeline test.

## E002: Extended DBSCAN sensitivity
Tested epsilon from 0.05 to 1.00.
Observed progressive cluster merging.

## E003: Controlled identity simulation
Three simulated identities, 20 samples each.
Cosine distance, min_samples=1.
Evaluation metric: Adjusted Rand Index (ARI).

## E004: Embedding noise robustness
Fixed eps=0.4 and min_samples=1.
Tested noise levels from 0.00 to 0.20.
One noise realization per level.

## Limitations
All four experiments used synthetic embeddings.
These results are preliminary and do not establish
real-world face recognition performance.
Further experiments must use real FaceNet embeddings,
labelled datasets, repeated trials and appropriate
evaluation protocols.

## Reproducibility
Original code and experimental notebook should be
preserved alongside these results.


## E005 — Repeated Noise-Robustness Experiment

**Objective:** Determine whether the embedding-noise sensitivity observed in E004 is consistent across repeated trials.

**Methodology:**
- Synthetic identities: 3
- Samples per identity: 20
- Total samples: 60
- Embedding dimensions: 128
- DBSCAN epsilon: 0.4
- DBSCAN min_samples: 1
- Distance metric: cosine
- Trials per noise level: 30
- Noise levels: 0.00, 0.02, 0.05, 0.10, 0.20
- Random seeds: 0–29

**Results:**

| Noise | Mean ARI | SD ARI | Mean clusters | Perfect recovery |
|---:|---:|---:|---:|---:|
| 0.00 | 1.0000 | 0.0000 | 3.0000 | 100% |
| 0.02 | 1.0000 | 0.0000 | 3.0000 | 100% |
| 0.05 | 1.0000 | 0.0000 | 3.0000 | 100% |
| 0.10 | 0.0003 | 0.0008 | 59.8667 | 0% |
| 0.20 | 0.0000 | 0.0000 | 60.0000 | 0% |

**Interpretation:**

The tested DBSCAN configuration consistently recovered all three synthetic identities at noise levels up to 0.05. At noise levels of 0.10 and above, clustering fragmented severely.

**Limitations:**
- Synthetic embeddings rather than FaceNet-generated face embeddings.
- Only one DBSCAN configuration was tested.
- Results do not establish real-world face-recognition performance.
- Additional experiments should investigate epsilon sensitivity and alternative clustering methods.

**Conclusion:** E005 reproduces the sharp noise-sensitivity transition observed in E004 across 30 trials per noise level.


## E006 — DBSCAN Parameter Sensitivity

**Objective:** Investigate whether tuning DBSCAN epsilon can compensate for increasing embedding noise.

**Experimental configuration:**
- Synthetic identities: 3
- Samples per identity: 20
- Embedding dimensions: 128
- Trials per condition: 30
- Noise levels: 0.05, 0.10, 0.15
- Epsilon values: 0.10–0.90, increments of 0.10
- min_samples: 1
- Distance metric: cosine
- Random seeds: 0–29
- Evaluation metric: Adjusted Rand Index (ARI)

**Results:**

| Noise | Epsilon | Mean ARI | SD ARI | Mean clusters | Perfect recovery |
|---:|---:|---:|---:|---:|---:|
| 0.05 | 0.10 | 0.0000 | 0.0000 | 60.0000 | 0.00% |
| 0.05 | 0.20 | 0.0000 | 0.0000 | 60.0000 | 0.00% |
| 0.05 | 0.30 | 0.9386 | 0.0440 | 5.4667 | 13.33% |
| 0.05 | 0.40 | 1.0000 | 0.0000 | 3.0000 | 100.00% |
| 0.05 | 0.50 | 1.0000 | 0.0000 | 3.0000 | 100.00% |
| 0.05 | 0.60 | 1.0000 | 0.0000 | 3.0000 | 100.00% |
| 0.05 | 0.70 | 1.0000 | 0.0000 | 3.0000 | 100.00% |
| 0.05 | 0.80 | 0.6919 | 0.3446 | 2.3333 | 46.67% |
| 0.05 | 0.90 | 0.0000 | 0.0000 | 1.0000 | 0.00% |
| 0.10 | 0.10 | 0.0000 | 0.0000 | 60.0000 | 0.00% |
| 0.10 | 0.20 | 0.0000 | 0.0000 | 60.0000 | 0.00% |
| 0.10 | 0.30 | 0.0000 | 0.0000 | 60.0000 | 0.00% |
| 0.10 | 0.40 | 0.0006 | 0.0012 | 59.7333 | 0.00% |
| 0.10 | 0.50 | 0.2402 | 0.1212 | 34.9333 | 0.00% |
| 0.10 | 0.60 | 0.9934 | 0.0112 | 3.2667 | 73.33% |
| 0.10 | 0.70 | 0.9709 | 0.1109 | 2.9333 | 93.33% |
| 0.10 | 0.80 | 0.0751 | 0.1946 | 1.1333 | 0.00% |
| 0.10 | 0.90 | 0.0000 | 0.0000 | 1.0000 | 0.00% |
| 0.15 | 0.10 | 0.0000 | 0.0000 | 60.0000 | 0.00% |
| 0.15 | 0.20 | 0.0000 | 0.0000 | 60.0000 | 0.00% |
| 0.15 | 0.30 | 0.0000 | 0.0000 | 60.0000 | 0.00% |
| 0.15 | 0.40 | 0.0000 | 0.0000 | 60.0000 | 0.00% |
| 0.15 | 0.50 | 0.0001 | 0.0004 | 59.9667 | 0.00% |
| 0.15 | 0.60 | 0.0289 | 0.0182 | 52.2333 | 0.00% |
| 0.15 | 0.70 | 0.7781 | 0.1796 | 7.5667 | 3.33% |
| 0.15 | 0.80 | 0.0000 | 0.0000 | 1.0000 | 0.00% |
| 0.15 | 0.90 | 0.0000 | 0.0000 | 1.0000 | 0.00% |


**Interpretation:**

- At noise 0.05, epsilon values from 0.40 to 0.70 achieved perfect recovery in all trials.
- At noise 0.10, epsilon 0.60 achieved the highest mean ARI (0.9934), with perfect recovery in 73.33% of trials.
- At noise 0.15, epsilon 0.70 achieved the highest mean ARI (0.7781), but perfect recovery occurred in only 3.33% of trials.
- A single fixed epsilon did not perform consistently across all noise conditions.

**Limitations:**
- Synthetic embeddings, not real FaceNet embeddings.
- Only one clustering algorithm and min_samples setting.
- Parameter values were evaluated on the same simulated conditions used to generate the results; this is not an independent test of an adaptive selection method.

**Conclusion:** E006 demonstrates that epsilon selection strongly influences clustering outcomes under simulated embedding noise. Further work should investigate principled parameter selection and real face embeddings.


## E007 — DBSCAN min_samples Sensitivity

### Objective
Evaluate how DBSCAN's min_samples parameter affects clustering
performance under different levels of synthetic embedding noise.

### Experimental configuration
- Synthetic identities: 3
- Samples per identity: 20
- Embedding dimensions: 128
- Trials per condition: 30
- Noise levels: 0.05, 0.10, 0.15
- min_samples: 1, 2, 3, 4, 5
- eps: 0.4
- Distance metric: cosine
- Embeddings: L2 normalized
- Total trials: 450

### Results
| Noise | min_samples | Mean ARI | Perfect recovery | Outcome |
|---:|---:|---:|---:|---|
| 0.05 | 1–5 | 1.0000 | 100% | 3 clusters |
| 0.10 | 1 | 0.0006 | 0% | 59.7 clusters on average |
| 0.10 | 2 | 0.0006 | 0% | 99% of samples marked as outliers |
| 0.10 | 3–5 | 0.0000 | 0% | All samples marked as outliers |
| 0.15 | 1 | 0.0000 | 0% | 60 clusters |
| 0.15 | 2–5 | 0.0000 | 0% | All samples marked as outliers |

### Interpretation
At eps=0.4, changing min_samples from 1 to 5 did not recover the
identities at higher noise. It mainly changed whether unmatched
samples became single-sample clusters or outliers.

### Correction
An earlier version added noise before the first normalization,
which greatly weakened it. These results replace that version.

### Limitations
- Synthetic embeddings were used, not actual FaceNet embeddings.
- Only three identity groups were simulated.
- The experiment did not include difficult boundary samples,
  overlapping identities, or realistic face-image variations.
- Results cannot establish that min_samples has no effect
  on real-world face clustering.

### Conclusion
No tested min_samples value compensated for noise of 0.10 or higher
at eps=0.4. This does not show its effect at other eps values or on
real face embeddings.


## E008 — Clustering Under Overlapping Identity Distributions

### Objective
Compare DBSCAN, K-Means and Agglomerative clustering under
progressively more difficult synthetic embedding distributions.

### Experimental configuration
- Synthetic identities: 3
- Samples per identity: 20
- Embedding dimensions: 128
- Trials per separation level: 30
- Separation levels: 0.75, 1.0, 1.5, 2.0
- DBSCAN eps: 0.3, 0.4, 0.5, 0.6
- DBSCAN min_samples: 2
- DBSCAN distance metric: cosine
- Embeddings: L2 normalized
- K-Means clusters: 3
- Agglomerative clusters: 3
- Total datasets: 120
- Total evaluations: 720

### Results: Mean ARI

| Separation | DBSCAN 0.3 | DBSCAN 0.4 | DBSCAN 0.5 | DBSCAN 0.6 | K-Means | Agglomerative |
|---|---:|---:|---:|---:|---:|---:|
| 0.75 | 0.0000 | 0.0000 | 0.0000 | 0.0025 | 0.9901 | 0.9255 |
| 1.00 | 0.0000 | 0.0000 | 0.0009 | 0.0981 | 1.0000 | 0.9966 |
| 1.50 | 0.0000 | 0.0058 | 0.7921 | 1.0000 | 1.0000 | 1.0000 |
| 2.00 | 0.0102 | 0.9513 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |

### Interpretation
DBSCAN performance was strongly influenced by identity separation
and the selected eps parameter.

K-Means and Agglomerative clustering performed strongly across
the tested conditions. Both were given the true number of clusters,
which is an important advantage over DBSCAN.

### Limitations
- All embeddings were synthetically generated.
- Synthetic separation does not represent measured facial similarity.
- Only three identities and one embedding-generation process were used.
- K-Means and Agglomerative clustering were supplied with the
  correct number of identities.
- Results do not establish real-world face recognition performance.

### Conclusion
The experiment demonstrates the sensitivity of DBSCAN to
embedding geometry and parameter selection under this synthetic
setup. Evaluation with actual FaceNet embeddings is required.

### Supporting files
- results/E008_summary.csv
- results/experimental_results.csv


## E009 — Real Face Recognition and Clustering on LFW

**Objective:** Evaluate the existing FaceNet + DBSCAN pipeline on real face images and compare clustering methods.

### Dataset and preprocessing
- Dataset: Labeled Faces in the Wild (LFW), funneled images.
- Selected subset: 20 identities, 20 images per identity (400 images).
- Face detector: MTCNN.
- Successful detections: 396/400 (99%).
- Failed detections: 4 images, excluded from clustering.
- Embedding model: InceptionResnetV1 pretrained on VGGFace2.
- Embedding dimensions: 512.
- Embeddings were L2-normalized.
- Distance metric: cosine.

### Baseline clustering
DBSCAN (eps=0.4, min_samples=1):
- Predicted clusters: 21.
- ARI: 0.997457.
- Pairwise precision: 1.0000.
- Pairwise recall: 0.9952.
- Pairwise F1: 0.9976.
- False merges: 0.
- False splits: 36.

### Clustering comparison
| Algorithm | Clusters | ARI | Pairwise F1 |
|---|---:|---:|---:|
| DBSCAN | 21 | 0.997457 | 0.9976 |
| K-Means | 20 | 1.000000 | 1.0000 |
| Agglomerative | 20 | 1.000000 | 1.0000 |

**Important limitation:** K-Means and Agglomerative were supplied the true number of identities (20). These are oracle-assisted comparisons, not equivalent unknown-identity clustering tests.

### DBSCAN epsilon sensitivity
| Epsilon | Clusters | ARI |
|---:|---:|---:|
| 0.40 | 21 | 0.997457 |
| 0.41 | 20 | 0.943810 |
| 0.42 | 18 | 0.897661 |
| 0.43 | 18 | 0.897661 |
| 0.45 | 16 | 0.777148 |
| 0.50 | 11 | 0.431621 |

Increasing epsilon reunited the fragmented David Beckham identity, but merged other identities. The best overall ARI in this tested range was at epsilon 0.40.

### Interpretation
The baseline pipeline performed strongly on this selected LFW subset. However, epsilon sensitivity revealed a trade-off between splitting images of the same person and merging different people.

This motivates investigating adaptive or locally informed clustering thresholds rather than assuming one global threshold is suitable for all identities.

### Limitations
- Only one balanced 20-identity subset was evaluated.
- LFW images are funneled/pre-aligned; this is not an uncontrolled photo collection.
- FaceNet was pretrained on VGGFace2 and was not fine-tuned on LFW.
- The four failed detections were excluded.
- K-Means and Agglomerative used the known identity count.
- Results do not establish generalization to arbitrary personal photo collections.
- No raw LFW images are included in the repository.

**Status:** Initial real-image evaluation completed. Further validation on additional subsets and more varied images is required.
