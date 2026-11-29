import numpy as np
import math
import pickle

class CategoricalNaiveBayes:
    def __init__(self, alpha=1.0, feature_weights=None):
        self.alpha = float(alpha)
        self.feature_weights = feature_weights
        self.weights = None
        self.classes = None
        self.numFeatures = 0

        self._classPriors = {}
        self._classCounts = {}
        self._featureProbs = {}
        self._featureValues = {}

    def _isMissing(self, val):
        if (val == None):
            return True
        if val != val: # nan check
            return True
        return False

    def _calcSU(self, colA, colB):
        countsA = {}
        countsB = {}
        countsAB = {}
        total = 0

        for i in range(0, len(colA)):
            a = colA[i]
            b = colB[i]
            if self._isMissing(a) or self._isMissing(b):
                continue

            total += 1
            if a in countsA:
                countsA[a] += 1
            else:
                countsA[a] = 1

            if b in countsB:
                countsB[b] += 1
            else:
                countsB[b] = 1

            pair = (a, b)
            if pair in countsAB:
                countsAB[pair] += 1
            else:
                countsAB[pair] = 1

        if (total == 0):
            return 0.0

        hA = 0.0
        for k in countsA:
            p = countsA[k] / total
            hA = hA - (p * math.log(p))
        hB = 0.0
        for k in countsB:
            p = countsB[k] / total
            hB = hB - (p * math.log(p))

        if (hA + hB == 0):
            return 0.0

        mi = 0.0
        for pair in countsAB:
            a = pair[0]
            b = pair[1]
            pAB = countsAB[pair] / total
            pA = countsA[a] / total
            pB = countsB[b] / total
            mi += pAB * math.log(pAB / (pA * pB))

        return (2.0*mi) / (hA+hB)

    # CFW weighting (Jiang et al 2019)
    def _computeCfwWeights(self, X, y):
        n = self.numFeatures
        cols = []
        for j in range(0, n):
            col = []
            for r in range(len(X)):
                col.append(X[r][j])
            cols.append(col)

        rel = [0.0] * n
        for i in range(n):
            rel[i] = self._calcSU(cols[i], y)

        redSum = [0.0] * n
        for i in range(n):
            for j in range(i+1, n):
                su = self._calcSU(cols[i], cols[j])
                redSum[i] += su
                redSum[j] += su

        weights = []
        for i in range(n):
            if (n > 1):
                avgRed = redSum[i] / (n-1)
            else:
                avgRed = 0.0
            d = rel[i] - avgRed
            weights.append(1.0 / (1.0 + math.exp(-d)))
        return np.array(weights)

    def fit(self, X, y):
        X = np.array(X)
        y = np.array(y)
        numSamples = len(X)
        self.numFeatures = len(X[0])

        classList = []
        for i in range(numSamples):
            if y[i] not in classList:
                classList.append(y[i])
        classList.sort()
        self.classes = np.array(classList)

        self._classPriors = {}
        self._classCounts = {}
        self._featureProbs = {}
        self._featureValues = {}

        for j in range(self.numFeatures):
            vals = set()
            for i in range(numSamples):
                val = X[i][j]
                if not self._isMissing(val):
                    vals.add(val)
            self._featureValues[j] = list(vals)

        for c in self.classes:
            rowsC = []
            for i in range(numSamples):
                if y[i] == c:
                    rowsC.append(X[i])

            countC = len(rowsC)
            self._classPriors[c] = countC / numSamples
            self._classCounts[c] = {}
            self._featureProbs[c] = {}

            for j in range(self.numFeatures):
                possibleVals = self._featureValues[j]
                numVals = len(possibleVals)
                counts = {}
                validCount = 0

                for i in range(countC):
                    val = rowsC[i][j]
                    if self._isMissing(val):
                        continue
                    validCount += 1
                    if val in counts:
                        counts[val] += 1
                    else:
                        counts[val] = 1

                self._classCounts[c][j] = validCount
                probs = {}
                if numVals > 0:
                    # laplace smoothing
                    denom = validCount + self.alpha*numVals
                    for v in possibleVals:
                        cnt = 0
                        if v in counts:
                            cnt = counts[v]
                        probs[v] = (cnt+self.alpha) / denom
                self._featureProbs[c][j] = probs

        if self.feature_weights is None:
            self.weights = np.array([1.0] * self.numFeatures)
        elif type(self.feature_weights) == str and self.feature_weights == 'cfw':
            self.weights = self._computeCfwWeights(X, y)
        else:
            w = []
            for item in self.feature_weights:
                w.append(float(item))
            if len(w) != self.numFeatures:
                raise ValueError("feature_weights length doesnt match feature count")
            self.weights = np.array(w)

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
                    w = self.weights[j]
                    if (w == 0):
                        continue
                    val = row[j]
                    if self._isMissing(val):
                        continue

                    probs = self._featureProbs[c][j]
                    if val in probs:
                        if probs[val] > 0:
                            logProb += w * math.log(probs[val])
                    else:
                        # unseen value
                        numVals = len(self._featureValues[j])
                        if numVals > 0 and self.alpha > 0:
                            validC = self._classCounts[c][j]
                            unseenProb = self.alpha / (validC + self.alpha * (numVals + 1))
                            logProb += w * math.log(unseenProb)
                rowScores.append(logProb)
            scores.append(rowScores)

        return scores

    def predict_proba(self, X):
        logScores = self._getLogScores(X)
        allProbs = []

        for i in range(len(logScores)):
            row = logScores[i]
            # prevent exp overflow
            maxVal = row[0]
            for k in range(1, len(row)):
                if row[k] > maxVal:
                    maxVal = row[k]

            expVals = []
            totalExp = 0.0
            for k in range(0, len(row)):
                e = math.exp(row[k] - maxVal)
                expVals.append(e)
                totalExp += e
            rowProbs = []
            for k in range(len(expVals)):
                rowProbs.append(expVals[k] / totalExp)
            allProbs.append(rowProbs)

        return np.array(allProbs)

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

    def save(self, path):
        f = open(path, 'wb')
        pickle.dump(self, f)
        f.close()

    @staticmethod
    def load(path):
        f = open(path, 'rb')
        model = pickle.load(f)
        f.close()
        return model
