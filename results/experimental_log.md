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
