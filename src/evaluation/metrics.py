from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score


def evaluate_clustering(true_labels, predicted_labels):
    """
    Evaluate predicted face clusters against reference labels.

    Args:
        true_labels: Known identity labels.
        predicted_labels: Cluster labels produced by the algorithm.

    Returns:
        Dictionary containing ARI and NMI scores.
    """

    if len(true_labels) != len(predicted_labels):
        raise ValueError("True labels and predicted labels must have equal lengths.")

    if len(true_labels) == 0:
        raise ValueError("Labels cannot be empty.")

    ari = adjusted_rand_score(true_labels, predicted_labels)

    nmi = normalized_mutual_info_score(true_labels, predicted_labels)

    return {"ARI": ari, "NMI": nmi}
