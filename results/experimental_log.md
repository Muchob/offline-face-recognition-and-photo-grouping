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
