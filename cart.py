"""Реализация дерева CART для лабораторных 3-5."""

from dataclasses import dataclass

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin


# eq=False сохраняет хэширование по id (удобно использовать лист как ключ словаря в бустинге)
@dataclass(eq=False)
class Node:
    value: object
    feature: int | None = None
    threshold: float | None = None
    left: "Node | None" = None
    right: "Node | None" = None


class Tree(BaseEstimator):
    def __init__(self, max_depth=None, min_samples_split=2, min_samples_leaf=1,
                 max_features=None, random_state=None):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.random_state = random_state

    def _resolve_max_features(self, n_features):
        if self.max_features is None:
            return n_features
        if self.max_features == "sqrt":
            return max(1, int(np.sqrt(n_features)))
        if self.max_features == "log2":
            return max(1, int(np.log2(n_features)))
        if isinstance(self.max_features, float):
            return max(1, int(n_features * self.max_features))
        if isinstance(self.max_features, int):
            return max(1, min(n_features, self.max_features))
        raise ValueError(f"Неподдерживаемое значение max_features: {self.max_features}")

    def _fit_tree(self, X, values):
        X = np.asarray(X, dtype=float)
        self.n_features_ = X.shape[1]
        self.feature_count_ = self._resolve_max_features(self.n_features_)
        self.rng_ = np.random.default_rng(self.random_state)
        self.root_ = self._grow(X, values, depth=0)
        return self

    def _grow(self, X, values, depth):
        # в листе храним либо вектор долей классов, либо среднее по y
        node = Node(value=values.mean(axis=0))
        if (
            (self.max_depth is not None and depth >= self.max_depth)
            or len(values) < max(self.min_samples_split, 2 * self.min_samples_leaf)
            or np.all(values == values[0])
        ):
            return node

        feature, threshold = self._find_split(X, values)
        if feature is None:
            return node

        left = X[:, feature] <= threshold
        node.feature = feature
        node.threshold = threshold
        node.left = self._grow(X[left], values[left], depth + 1)
        node.right = self._grow(X[~left], values[~left], depth + 1)
        return node

    def _split_gains(self, ordered_values, positions):
        n = len(ordered_values)
        n_left = positions
        n_right = n - positions

        if ordered_values.ndim == 2:
            # классификация: уменьшение взвешенного критерия Джини
            total_counts = ordered_values.sum(axis=0)
            parent_gini = 1.0 - np.sum((total_counts / n) ** 2)
            left_counts = np.cumsum(ordered_values, axis=0)[positions - 1]
            right_counts = total_counts - left_counts
            left_gini = 1.0 - np.sum((left_counts / n_left[:, None]) ** 2, axis=1)
            right_gini = 1.0 - np.sum((right_counts / n_right[:, None]) ** 2, axis=1)
            return n * parent_gini - (n_left * left_gini + n_right * right_gini)

        # регрессия: уменьшение суммы квадратов ошибок (SSE)
        # центрируем y для численной устойчивости при больших значениях
        centered = ordered_values - ordered_values.mean()
        total_sq = np.sum(centered ** 2)
        total_sum = np.sum(centered)
        left_sum = np.cumsum(centered)[positions - 1]
        right_sum = total_sum - left_sum
        left_sq = np.cumsum(centered ** 2)[positions - 1]
        right_sq = total_sq - left_sq
        left_sse = left_sq - (left_sum ** 2) / n_left
        right_sse = right_sq - (right_sum ** 2) / n_right
        parent_sse = total_sq - (total_sum ** 2) / n
        return parent_sse - (left_sse + right_sse)

    def _find_split(self, X, values):
        if values.ndim == 2:
            tolerance = 1e-12 * len(values)
        else:
            centered = values - values.mean()
            tolerance = 1e-12 * np.sum(centered ** 2)

        best_gain = -np.inf
        best_feature, best_threshold = None, None

        features = np.arange(self.n_features_)
        if self.feature_count_ < self.n_features_:
            features = self.rng_.choice(features, self.feature_count_, replace=False)

        for feature in features:
            order = np.argsort(X[:, feature], kind="stable")
            ordered_feature = X[order, feature]
            # разрезы берем только между разными значениями с учетом min_samples_leaf
            positions = np.flatnonzero(ordered_feature[:-1] < ordered_feature[1:]) + 1
            positions = positions[
                (positions >= self.min_samples_leaf)
                & (len(values) - positions >= self.min_samples_leaf)
            ]
            if not len(positions):
                continue

            gains = self._split_gains(values[order], positions)
            best_pos = int(gains.argmax())
            gain = gains[best_pos]
            if gain > best_gain + tolerance:
                cut = positions[best_pos]
                best_gain = gain
                best_feature = feature
                lower, upper = ordered_feature[cut - 1:cut + 1]
                midpoint = lower / 2 + upper / 2
                best_threshold = midpoint if lower <= midpoint < upper else lower

        return best_feature, best_threshold

    def leaf_nodes(self, X):
        for row in np.asarray(X, dtype=float):
            node = self.root_
            while node.feature is not None:
                node = node.left if row[node.feature] <= node.threshold else node.right
            yield node

    def _leaf_values(self, X):
        return np.asarray([node.value for node in self.leaf_nodes(X)])


class MyTreeClassifier(ClassifierMixin, Tree):
    def fit(self, X, y):
        self.classes_, labels = np.unique(y, return_inverse=True)
        return self._fit_tree(X, np.eye(len(self.classes_))[labels])

    def predict_proba(self, X):
        return self._leaf_values(X)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


class MyTreeRegressor(RegressorMixin, Tree):
    def fit(self, X, y):
        return self._fit_tree(X, np.asarray(y, dtype=float))

    def predict(self, X):
        return self._leaf_values(X)
