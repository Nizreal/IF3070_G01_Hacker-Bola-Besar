# CART Decision Tree (Gini impurity)
# References: Breiman et al. (1984), Classification and Regression Trees;
# scikit-learn documentation (1.10.6 Tree algorithms: CART).

import math
import pickle
import numpy as np


def is_missing(value):
    if value is None:
        return True
    if isinstance(value, (float, np.floating)) and math.isnan(float(value)):
        return True
    return False


def calc_gini(y):
    total = len(y)
    if total == 0:
        return 0.0

    counts = {}
    for label in y:
        if label in counts:
            counts[label] = counts[label] + 1
        else:
            counts[label] = 1

    sum_sq_probs = 0.0
    for count in counts.values():
        prob = count / total
        sum_sq_probs = sum_sq_probs + (prob * prob)

    return 1.0 - sum_sq_probs


def majority_class(y):
    counts = {}
    for label in y:
        if label in counts:
            counts[label] = counts[label] + 1
        else:
            counts[label] = 1

    best_label = None
    best_count = -1
    for label, count in counts.items():
        if count > best_count:
            best_count = count
            best_label = label

    return best_label


def positive_prob(y, positive_label=1):
    total = len(y)
    if total == 0:
        return 0.0

    pos_count = 0
    for label in y:
        if label == positive_label:
            pos_count = pos_count + 1

    return pos_count / total


def is_numeric_column(col_values):
    for val in col_values:
        if not is_missing(val):
            if isinstance(val, (int, float, np.integer, np.floating)) and not isinstance(val, bool):
                return True
            return False
    return True


def get_numeric_thresholds(col_values, y, max_candidates=32):
    pairs = []
    for i in range(len(col_values)):
        val = col_values[i]
        if not is_missing(val):
            pairs.append((float(val), y[i]))

    if len(pairs) < 2:
        return []

    pairs.sort()

    midpoints = []
    for i in range(len(pairs) - 1):
        val_now, label_now = pairs[i]
        val_next, label_next = pairs[i + 1]
        if val_now != val_next and label_now != label_next:
            mid = (val_now + val_next) / 2.0
            if len(midpoints) == 0 or mid != midpoints[-1]:
                midpoints.append(mid)

    if len(midpoints) <= max_candidates:
        return midpoints

    step = len(midpoints) / max_candidates
    selected = []
    idx = 0.0
    while int(idx) < len(midpoints) and len(selected) < max_candidates:
        selected.append(midpoints[int(idx)])
        idx = idx + step

    return selected


class Node:
    def __init__(self):
        self.is_leaf = False
        self.prediction = None
        self.prob = 0.0
        self.feature_idx = None
        self.is_numeric = True
        self.threshold = None
        self.left = None
        self.right = None
        self.default_dir = "left"


class DecisionTreeModel:
    def __init__(self, max_depth=8, min_samples_split=10, min_gain=1e-4, max_candidates=32):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_gain = min_gain
        self.max_candidates = max_candidates
        self.root = None
        self.col_is_numeric = []
        self.fallback_class = None
        self.fallback_prob = 0.5

    def score_split(self, col_values, y, threshold, is_numeric):
        left_y = []
        right_y = []
        valid_y = []

        for i in range(len(col_values)):
            val = col_values[i]
            if is_missing(val):
                continue

            valid_y.append(y[i])
            if is_numeric:
                go_left = float(val) <= threshold
            else:
                go_left = val == threshold

            if go_left:
                left_y.append(y[i])
            else:
                right_y.append(y[i])

        total_valid = len(valid_y)
        if total_valid == 0 or len(left_y) == 0 or len(right_y) == 0:
            return -1.0

        parent_gini = calc_gini(valid_y)
        w_left = len(left_y) / total_valid
        w_right = len(right_y) / total_valid
        weighted_gini = (w_left * calc_gini(left_y)) + (w_right * calc_gini(right_y))

        return parent_gini - weighted_gini

    def find_best_split(self, X, y):
        best_gain = -1.0
        best_col = None
        best_threshold = None

        n_features = X.shape[1]
        for col_idx in range(n_features):
            col_values = X[:, col_idx]
            numeric = self.col_is_numeric[col_idx]

            if numeric:
                candidates = get_numeric_thresholds(col_values, y, self.max_candidates)
            else:
                candidates = []
                for val in col_values:
                    if not is_missing(val) and val not in candidates:
                        candidates.append(val)

            for cand in candidates:
                gain = self.score_split(col_values, y, cand, numeric)
                if gain > best_gain:
                    best_gain = gain
                    best_col = col_idx
                    best_threshold = cand

        return best_gain, best_col, best_threshold

    def build_tree(self, X, y, depth):
        node = Node()
        node.prediction = majority_class(y)
        node.prob = positive_prob(y, positive_label=1)

        if len(set(y)) <= 1:
            node.is_leaf = True
            return node

        if self.max_depth is not None and depth >= self.max_depth:
            node.is_leaf = True
            return node

        if len(y) < self.min_samples_split:
            node.is_leaf = True
            return node

        best_gain, best_col, best_threshold = self.find_best_split(X, y)

        if best_col is None or best_gain < self.min_gain:
            node.is_leaf = True
            return node

        col_values = X[:, best_col]
        numeric = self.col_is_numeric[best_col]
        left_idx = []
        right_idx = []
        missing_idx = []

        for i in range(len(col_values)):
            val = col_values[i]
            if is_missing(val):
                missing_idx.append(i)
            elif numeric:
                if float(val) <= best_threshold:
                    left_idx.append(i)
                else:
                    right_idx.append(i)
            else:
                if val == best_threshold:
                    left_idx.append(i)
                else:
                    right_idx.append(i)

        if len(left_idx) >= len(right_idx):
            default_dir = "left"
            for idx in missing_idx:
                left_idx.append(idx)
        else:
            default_dir = "right"
            for idx in missing_idx:
                right_idx.append(idx)

        if len(left_idx) == 0 or len(right_idx) == 0:
            node.is_leaf = True
            return node

        node.feature_idx = best_col
        node.is_numeric = numeric
        node.threshold = best_threshold
        node.default_dir = default_dir
        node.left = self.build_tree(X[left_idx], y[left_idx], depth + 1)
        node.right = self.build_tree(X[right_idx], y[right_idx], depth + 1)

        return node

    def fit(self, X_train, y_train):
        X_arr = np.asarray(X_train, dtype=object)
        y_arr = np.asarray(y_train)

        self.fallback_class = majority_class(y_arr)
        self.fallback_prob = positive_prob(y_arr, positive_label=1)
        self.col_is_numeric = []
        for col_idx in range(X_arr.shape[1]):
            self.col_is_numeric.append(is_numeric_column(X_arr[:, col_idx]))

        self.root = self.build_tree(X_arr, y_arr, depth=0)
        return self

    def traverse_to_leaf(self, row):
        current = self.root
        while not current.is_leaf:
            val = row[current.feature_idx]

            if is_missing(val):
                if current.default_dir == "left":
                    current = current.left
                else:
                    current = current.right
            elif current.is_numeric:
                if float(val) <= current.threshold:
                    current = current.left
                else:
                    current = current.right
            else:
                if val == current.threshold:
                    current = current.left
                else:
                    current = current.right

        return current

    def predict(self, X):
        X_arr = np.asarray(X, dtype=object)
        preds = []
        for i in range(len(X_arr)):
            leaf = self.traverse_to_leaf(X_arr[i])
            if leaf.prediction is None:
                preds.append(self.fallback_class)
            else:
                preds.append(leaf.prediction)
        return np.array(preds)

    def predict_proba(self, X):
        X_arr = np.asarray(X, dtype=object)
        probs = []
        for i in range(len(X_arr)):
            leaf = self.traverse_to_leaf(X_arr[i])
            if leaf.prob is None:
                probs.append(self.fallback_prob)
            else:
                probs.append(leaf.prob)
        return np.array(probs, dtype=float)

    def save(self, filepath):
        with open(filepath, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(filepath):
        with open(filepath, "rb") as f:
            return pickle.load(f)
