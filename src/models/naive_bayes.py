import numpy as np
import math

class CategoricalNaiveBayes:
    def __init__(self, alpha=1.0):
        self.alpha = float(alpha)
        self.classes = None
        self.numFeatures = 0

        self._classPriors = {}
        self._featureProbs = {}
        self._featureValues = {}

    def fit(self, X, y):
        X = np.array(X)
        y = np.array(y)
        numSamples = len(X)
        self.numFeatures = len(X[0])

        classList = []
        for i in range(numSamples):
            if y[i] not in classList:
                classList.append(y[i])
        self.classes = np.array(classList)

        self._classPriors = {}
        self._featureProbs = {}
        self._featureValues = {}

        for j in range(self.numFeatures):
            vals = set()
            for i in range(numSamples):
                vals.add(X[i][j])
            self._featureValues[j] = list(vals)

        for c in self.classes:
            rowsC = []
            for i in range(numSamples):
                if y[i] == c:
                    rowsC.append(X[i])

            countC = len(rowsC)
            self._classPriors[c] = countC / numSamples
            self._featureProbs[c] = {}

            for j in range(self.numFeatures):
                possibleVals = self._featureValues[j]
                numVals = len(possibleVals)
                counts = {}

                for i in range(countC):
                    val = rowsC[i][j]
                    if val in counts:
                        counts[val] += 1
                    else:
                        counts[val] = 1

                probs = {}
                if numVals > 0:
                    # laplace smoothing
                    denom = countC + self.alpha*numVals
                    for v in possibleVals:
                        cnt = 0
                        if v in counts:
                            cnt = counts[v]
                        probs[v] = (cnt+self.alpha) / denom
                self._featureProbs[c][j] = probs

        return self

    def _getLogScores(self, X):
        X = np.array(X)
        numSamples = len(X)
        numClasses = len(self.classes)
        scores = []

        for i in range(numSamples):
            row = X[i]
            rowScores = []
            for cIdx in range(numClasses):
                c = self.classes[cIdx]
                logProb = math.log(self._classPriors[c])
                for j in range(self.numFeatures):
                    val = row[j]
                    probs = self._featureProbs[c][j]
                    if val in probs:
                        if probs[val] > 0:
                            logProb += math.log(probs[val])
                rowScores.append(logProb)
            scores.append(rowScores)

        return scores

    def predict(self, X):
        logScores = self._getLogScores(X)
        preds = []

        for i in range(len(logScores)):
            bestIdx = 0
            bestScore = logScores[i][0]
            for cIdx in range(1, len(self.classes)):
                if logScores[i][cIdx] > bestScore:
                    bestScore = logScores[i][cIdx]
                    bestIdx = cIdx
            preds.append(self.classes[bestIdx])

        return np.array(preds)
