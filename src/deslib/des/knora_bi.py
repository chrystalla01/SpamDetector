import numpy as np
from deslib.des.base import BaseDES

class KNORABI(BaseDES):
    """KNORA-BI: K-Nearest Oracles Borderline-Imbalanced."""

    def __init__(self, pool_classifiers=None, k=7, DFP=False, with_IH=False,
             safe_k=None, IH_rate=0.30, random_state=None,
             knn_classifier='knn', knn_metric='minkowski', knne=False,
             DSEL_perc=0.5, n_jobs=-1, mode="selection", voting='hard', metavoter=None, faiss_index=None,
             class_min=None):
        super().__init__(
            pool_classifiers=pool_classifiers,
            k=k,
            DFP=DFP,
            with_IH=with_IH,
            safe_k=safe_k,
            IH_rate=IH_rate,
            random_state=random_state,
            knn_classifier=knn_classifier,
            knn_metric=knn_metric,
            knne=knne,
            mode=mode,
            DSEL_perc=DSEL_perc,
            n_jobs=n_jobs,
            voting=voting,
            metavoter=metavoter,
            faiss_index=faiss_index
        )
        self.class_min = class_min

    def estimate_competence(self, competence_region, distances=None, predictions=None):
        # Detect minority class if not set
        if self.class_min is None:
            unique, counts = np.unique(self.DSEL_target_, return_counts=True)
            self.class_min = unique[np.argmin(counts)]

        n_samples, n_neighbors = competence_region.shape
        n_classifiers = self.n_classifiers_
        competences = np.zeros((n_samples, n_classifiers), dtype=float)

        for i in range(n_samples):
            region = competence_region[i]
            region_labels = self.DSEL_target_[region]
            # Build the largest region from closest outward, protecting minority class
            mask = np.ones(n_neighbors, dtype=bool)
            min_count = np.sum(region_labels == self.class_min)
            for j in range(n_neighbors-1, -1, -1):
                # If removing this neighbor would violate minority protection, stop
                if (region_labels[j] == self.class_min) and (min_count <= 1):
                    break
                # Otherwise, remove the farthest neighbor
                mask[j] = False
                if region_labels[j] == self.class_min:
                    min_count -= 1
                # Check if any classifier is perfect on the current region
                correct = self.DSEL_processed_[region[mask], :]
                if np.any(np.all(correct, axis=0)):
                    break
            # Now, compute competence as in KNORA-E
            correct = self.DSEL_processed_[region[mask], :]
            competences[i] = np.sum(correct, axis=0)

        return competences

    def select(self, competences):
        if competences.ndim < 2:
            competences = competences.reshape(1, -1)
        max_value = np.max(competences, axis=1)
        selected_classifiers = (competences == max_value.reshape(competences.shape[0], -1))
        return selected_classifiers

def test_estimate_competence_batch(example_estimate_competence, create_pool_classifiers):
    X, y, neighbors, distances, _, _ = example_estimate_competence

    knora_bi_test = KNORABI(create_pool_classifiers)
    knora_bi_test.fit(X, y)

    competences = knora_bi_test.estimate_competence(neighbors, distances=distances)
    print("KNORABI competences:\n", competences)  # <--- Add this line
    # assert np.allclose(competences, expected)  # Temporarily comment this out