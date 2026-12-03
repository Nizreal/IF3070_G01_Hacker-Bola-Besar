import pickle
import numpy as np
from collections import Counter

class knn():

    def __init__(self, k):
        self.k = k

    def fit(self, x, y):
        self.x_tr = x
        self.y_tr = y

    def predict(self, x_tests):
        predictions = []
        for x_tes in x_tests:
            result = self.predict_calc(x_tes)
            predictions.append(result)
        return np.array(predictions)

    def predict_proba(self, x_tests):
        probas = []
        for x_tes in x_tests:
            result = self.predict_proba_calc(x_tes)
            probas.append(result)
        return np.array(probas)

    # Fungsi internal untuk mengambil label k tetangga terdekat
    def get_k_neighbors(self, x_tes):
        distances = []
        for x_new in self.x_tr:
            result = self.euclidean(x_tes, x_new)
            distances.append(result)

        kn_sort_index = np.argsort(distances)[:self.k]
        kn_change_index = [self.y_tr[i] for i in kn_sort_index]
        return kn_change_index

    # Fungsi Internal untuk predict
    def predict_calc(self, x_tes):
        kn_change_index = self.get_k_neighbors(x_tes)
        most_common = Counter(kn_change_index).most_common(1)[0][0]
        return most_common

    # Fungsi Internal untuk predict_proba (proporsi kelas 0 dan kelas 1)
    def predict_proba_calc(self, x_tes):
        kn_change_index = self.get_k_neighbors(x_tes)
        p1 = sum(1 for label in kn_change_index if label == 1) / self.k
        p0 = 1.0 - p1
        return [p0, p1]

    # Fungsi Internal untuk perhitungan mencari jarak (euclidean, basically pitagoras type shi)
    def euclidean(self, a, b):
        return np.sqrt(np.sum((a - b)**2))

    def save(self, filepath):
        with open(filepath, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(filepath):
        with open(filepath, "rb") as f:
            return pickle.load(f)