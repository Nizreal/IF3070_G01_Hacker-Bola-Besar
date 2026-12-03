# CART Decision Tree using Gini Impurity
# Reference: https://www.geeksforgeeks.org/machine-learning/cart-classification-and-regression-tree-in-machine-learning/
# Reference: https://www.geeksforgeeks.org/machine-learning/implementing-cart-classification-and-regression-tree-in-python/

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

    _, counts = np.unique(y, return_counts=True)
    probs = counts / total
    return float(1.0 - np.sum(probs * probs))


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

# Reference: https://www.geeksforgeeks.org/python/numpy-indexing/
# Reference: https://www.geeksforgeeks.org/data-analysis/data-cleaning-with-numpy/
def get_numeric_thresholds(col_values, y, max_candidates=32):
    col_float = np.asarray(col_values, dtype=float)
    valid_mask = ~np.isnan(col_float)
    valid_x = col_float[valid_mask]
    valid_y = np.asarray(y)[valid_mask]

    if len(valid_x) < 2:
        return []

    order = np.lexsort((valid_y, valid_x))
    sorted_x = valid_x[order]
    sorted_y = valid_y[order]

    change_mask = (sorted_x[:-1] != sorted_x[1:]) & (sorted_y[:-1] != sorted_y[1:])
    change_idx = np.flatnonzero(change_mask)
    if len(change_idx) == 0:
        return []

    raw_midpoints = (sorted_x[change_idx] + sorted_x[change_idx + 1]) / 2.0
    midpoints = np.unique(raw_midpoints).tolist()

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

    def score_numeric_split(self, valid_x, valid_y, parent_gini, threshold):
        left_mask = valid_x <= threshold
        total_valid = len(valid_y)
        n_left = int(np.sum(left_mask))
        n_right = total_valid - n_left
        if n_left == 0 or n_right == 0:
            return -1.0

        gini_left = calc_gini(valid_y[left_mask])
        gini_right = calc_gini(valid_y[~left_mask])
        w_left = n_left / total_valid
        w_right = n_right / total_valid
        weighted_gini = (w_left * gini_left) + (w_right * gini_right)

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
                col_float = np.asarray(col_values, dtype=float)
                valid_mask = ~np.isnan(col_float)
                valid_x = col_float[valid_mask]
                valid_y = y[valid_mask]
                if len(valid_y) < 2:
                    continue

                parent_gini = calc_gini(valid_y)
                candidates = get_numeric_thresholds(valid_x, valid_y, self.max_candidates)
                for cand in candidates:
                    gain = self.score_numeric_split(valid_x, valid_y, parent_gini, cand)
                    if gain > best_gain:
                        best_gain = gain
                        best_col = col_idx
                        best_threshold = cand
            else:
                candidates = []
                for val in col_values:
                    if not is_missing(val) and val not in candidates:
                        candidates.append(val)

                for cand in candidates:
                    gain = self.score_split(col_values, y, cand, False)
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

    def plot_tree(self, feature_names=None, top_n=7, save_path=None, figsize=(14, 7)):
        if self.root is None:
            raise ValueError("Model belum di-fit.")

        import os
        import matplotlib.pyplot as plt

        expanded_ids = set()
        queue = [self.root]
        while len(queue) > 0:
            node = queue.pop(0)
            if node.is_leaf:
                continue
            if top_n is not None and len(expanded_ids) >= top_n:
                break
            expanded_ids.add(id(node))
            queue.append(node.left)
            queue.append(node.right)

        fig, ax = plt.subplots(figsize=figsize)
        max_depth = [0]

        def draw(node, depth, x_left, x_right):
            if depth > max_depth[0]:
                max_depth[0] = depth

            x = (x_left + x_right) / 2.0
            y = float(-depth)
            is_expanded = (not node.is_leaf) and (id(node) in expanded_ids)

            if is_expanded:
                left_x = (x_left + x) / 2.0
                right_x = (x + x_right) / 2.0
                child_y = float(-(depth + 1))

                ax.plot([x, left_x], [y, child_y], color="#718096", lw=1.4, zorder=1)
                ax.plot([x, right_x], [y, child_y], color="#718096", lw=1.4, zorder=1)
                ax.text((x + left_x) / 2.0, (y + child_y) / 2.0, "True", fontsize=8, ha="center", va="center", bbox={"fc": "white", "ec": "none"}, zorder=2)
                ax.text((x + right_x) / 2.0, (y + child_y) / 2.0, "False", fontsize=8, ha="center", va="center", bbox={"fc": "white", "ec": "none"}, zorder=2)

                draw(node.left, depth + 1, x_left, x)
                draw(node.right, depth + 1, x, x_right)

                feat = feature_names[node.feature_idx] if feature_names is not None else f"fitur_{node.feature_idx}"
                cond = f"<= {node.threshold:.3f}" if node.is_numeric else f"== {node.threshold}"
                label = f"{feat}\n{cond}"
                fc, ec = "#ebf8ff", "#3182ce"
            elif node.is_leaf:
                label = f"Leaf\nclass={node.prediction}\np={node.prob:.2f}"
                fc, ec = ("#fff5f5", "#c53030") if node.prediction == 1 else ("#e6fffa", "#2c7a7b")
            else:
                label = f"...\nclass={node.prediction}\np={node.prob:.2f}"
                fc, ec = "#edf2f7", "#718096"

            ax.text(x, y, label, fontsize=8.5, ha="center", va="center", bbox={"boxstyle": "round,pad=0.35", "fc": fc, "ec": ec, "lw": 1.2}, zorder=3)

        draw(self.root, 0, 0.0, 1.0)
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(-max_depth[0] - 0.6, 0.6)
        ax.axis("off")
        ax.set_title(f"Decision Tree (Top-{len(expanded_ids)} Percabangan)", fontsize=11, fontweight="bold")
        fig.tight_layout()

        if save_path is not None:
            folder = os.path.dirname(str(save_path))
            if folder:
                os.makedirs(folder, exist_ok=True)
            fig.savefig(save_path, dpi=150, bbox_inches="tight")

        return fig

    def save(self, filepath):
        with open(filepath, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(filepath):
        with open(filepath, "rb") as f:
            return pickle.load(f)
