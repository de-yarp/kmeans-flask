import numpy as np


class KMeans:
    def __init__(self, K: int, max_iter: int, num_restarts: int, seed: int):
        self.K = K
        self.max_iter = max_iter
        self.num_restarts = num_restarts
        self.rng: np.random.Generator = np.random.default_rng(seed)
        self.centroids: list[np.ndarray] = []
        self.labels: np.ndarray = np.array([])
        self.inertia: np.floating = np.float32(0)

    @staticmethod
    def _get_outer_product(
        points: list[np.ndarray] | np.ndarray, data: np.ndarray
    ) -> np.ndarray:
        points_broadcasted = np.array(points)[:, np.newaxis, :]
        data_broadcasted = data[np.newaxis, :, :]

        return np.linalg.norm(points_broadcasted - data_broadcasted, axis=2).T  # (N, K)

    def _assign_features(
        self, centroids: list[np.ndarray] | np.ndarray, data: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        outer_product = self._get_outer_product(centroids, data)
        labels = np.argmin(
            outer_product, axis=1
        )  # (N, ) where each value is the index of the closest centroid to the point n

        return labels, outer_product

    def _init_centroids(
        self, data: np.ndarray
    ) -> tuple[list[np.ndarray], np.ndarray, np.ndarray]:
        centroids = []
        p_idx = self.rng.choice(len(data))
        centroids.append(data[p_idx])
        for _ in range(self.K - 1):
            outer_product = self._get_outer_product(centroids, data)
            min_distances = outer_product.min(axis=1)
            probas = min_distances / min_distances.sum()
            p_idx = self.rng.choice(len(data), p=probas)
            centroids.append(data[p_idx])

        labels, outer_product = self._assign_features(centroids, data)

        return centroids, labels, outer_product

    def fit(self, data: np.ndarray):
        def _get_inertia(
            distances_to_centroids: np.ndarray, labels: np.ndarray
        ) -> np.floating:
            return np.square(
                distances_to_centroids[np.arange(len(labels)), labels]
            ).sum()

        best_centroids = None
        best_labels = None
        best_inertia = np.inf

        for num_iter in range(self.num_restarts):
            cur_centroids, cur_labels, outer_product = self._init_centroids(data)
            cur_inertia = _get_inertia(outer_product, cur_labels)

            if num_iter == 0:
                best_centroids, best_labels = cur_centroids, cur_labels
                best_inertia = cur_inertia

            if num_iter != 0 and np.array_equal(cur_labels, best_labels):
                break
            if num_iter != 0 and cur_inertia < best_inertia:
                best_centroids = cur_centroids
                best_labels = cur_labels
                best_inertia = cur_inertia

            prev_labels = np.empty(cur_labels.shape, dtype=cur_labels.dtype)
            for _ in range(self.max_iter):
                new_centroids = [0 for _ in range(self.K)]
                for i in range(self.K):
                    new_centroids[i] = data[cur_labels == i].mean(axis=0)
                cur_labels, outer_product = self._assign_features(new_centroids, data)

                if np.array_equal(cur_labels, prev_labels):
                    break
                cur_inertia = _get_inertia(outer_product, cur_labels)
                if cur_inertia < best_inertia:
                    best_centroids = cur_centroids
                    best_labels = cur_labels
                    best_inertia = cur_inertia
                prev_labels = cur_labels

        self.centroids = best_centroids
        self.labels = best_labels
        self.inertia = best_inertia
