import pickle
import numpy as np
from collections import Counter

class knn():

    def __init__( self, k ) :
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

    # Fungsi Internal untuk predict
    def predict_calc(self, x_tes):
        distances = []
        for x_new in self.x_tr:
            result = self.euclidean(x_tes, x_new)
            distances.append(result)

        kn_sort_index = np.argsort(distances)[:self.k]
        kn_change_index = [self.y_tr[i] for i in kn_sort_index]

        most_common = Counter(kn_change_index).most_common(1)[0][0]
        return most_common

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