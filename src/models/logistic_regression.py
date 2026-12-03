"""
Logistic Regression from scratch (NumPy).

Referensi:
- [15] M. L. Khodra, "Logistic Regression: What & Why," YouTube, 2021.
- [16] M. L. Khodra, "Logistic Regression: Stochastic Gradient Ascent," YouTube, 2021.
- [26] GeeksforGeeks, "Logistic Regression in Machine Learning."
- J. Nocedal & S. J. Wright, Numerical Optimization (2nd ed., 2006), Ch. 7.2
  (Two-loop L-BFGS recursion untuk optimasi kuasi-Newton; spesifikasi bonus).
"""

import pickle
import numpy as np


class logistic_regression:
    def __init__(
        self,
        penalty=None,
        lam=0.0,
        l1_ratio=0.5,
        lr=0.15,
        n_iter=500,
        tol=1e-6,
        optimizer="bgd",
        batch_size=256,
        random_state=42,
        record_path=False,
    ):
        self.penalty = penalty
        self.lam = lam
        self.l1_ratio = l1_ratio
        self.lr = float(lr)
        self.n_iter = n_iter
        self.tol = tol
        self.optimizer = optimizer
        self.batch_size = batch_size
        self.random_state = random_state
        self.record_path = record_path
        self.intercept_ = 0.0
        self.coef_ = np.empty(0, dtype=float)
        self.classes_ = np.empty(0)
        self.loss_history_ = []
        self.path_history_ = []

    @staticmethod
    def _sigmoid(z):
        return 1.0 / (1.0 + np.exp(-np.clip(z, -500.0, 500.0)))

    @staticmethod
    def _soft_threshold(u, thr):
        return u if thr <= 0.0 else np.sign(u) * np.maximum(np.abs(u) - thr, 0.0)

    def _loss(self, z, y, b):
        neg_lcl = float(np.mean(np.logaddexp(0.0, z) - y * z))

        if self.penalty is None:
            return neg_lcl
        if self.penalty == "l1":
            return neg_lcl + self.lam * float(np.abs(b).sum())
        if self.penalty == "l2":
            return neg_lcl + 0.5 * self.lam * float(b @ b)
        if self.penalty == "elasticnet":
            l1 = self.lam * self.l1_ratio
            l2 = self.lam * (1.0 - self.l1_ratio)
            return neg_lcl + 0.5 * l2 * float(b @ b) + l1 * float(np.abs(b).sum())
        raise ValueError(f"Unsupported penalty: {self.penalty}")

    def _update(self, X_b, y_b, b0, b):
        p = self._sigmoid(b0 + X_b @ b)
        diff = (y_b - p) / len(y_b)
        d_lcl_b0 = float(diff.sum())
        d_lcl_b = X_b.T @ diff

        b0_new = b0 + self.lr * d_lcl_b0
        if self.penalty is None:
            b_new = b + self.lr * d_lcl_b
        elif self.penalty == "l1":
            b_new = self._soft_threshold(b + self.lr * d_lcl_b, self.lr * self.lam)
        elif self.penalty == "l2":
            b_new = b + self.lr * (d_lcl_b - self.lam * b)
        elif self.penalty == "elasticnet":
            l1 = self.lam * self.l1_ratio
            l2 = self.lam * (1.0 - self.l1_ratio)
            b_new = self._soft_threshold(b + self.lr * (d_lcl_b - l2 * b), self.lr * l1)
        else:
            raise ValueError(f"Unsupported penalty: {self.penalty}")
        return b0_new, b_new

    def _fit_lbfgs(self, X, y_bin):
        """Two-loop L-BFGS dengan Armijo backtracking (Nocedal & Wright, 2006)."""
        if self.penalty not in (None, "l2"):
            raise ValueError("L-BFGS only supports penalty=None or 'l2'.")
        n, d = X.shape
        lam_l2 = float(self.lam) if self.penalty == "l2" else 0.0
        m_hist = 12
        v = np.zeros(d + 1, dtype=float)

        def val_grad(x):
            w, b0 = x[:-1], float(x[-1])
            z = b0 + X @ w
            loss = float(np.mean(np.logaddexp(0.0, z) - y_bin * z)) + 0.5 * lam_l2 * float(w @ w)
            diff = (self._sigmoid(z) - y_bin) / n
            g = np.empty_like(x)
            g[:-1] = X.T @ diff + lam_l2 * w
            g[-1] = float(diff.sum())
            return loss, g

        S, Y, RHO = [], [], []
        fv, g = val_grad(v)
        for _ in range(self.n_iter):
            if np.linalg.norm(g) < self.tol:
                break
            q = g.copy()
            alphas = []
            for s, yk, rho in zip(reversed(S), reversed(Y), reversed(RHO)):
                al = rho * float(s @ q)
                alphas.append(al)
                q -= al * yk
            r_dir = (float(S[-1] @ Y[-1]) / max(float(Y[-1] @ Y[-1]), 1e-12)) * q if S else q
            for s, yk, rho, al in zip(S, Y, RHO, reversed(alphas)):
                r_dir += s * (al - rho * float(yk @ r_dir))

            d_dir = -r_dir
            dg = float(d_dir @ g)
            if dg >= 0.0:
                d_dir = -g
                dg = float(d_dir @ g)
                S.clear(); Y.clear(); RHO.clear()

            step = 1.0
            for _ in range(15):
                vn = v + step * d_dir
                fn, gn = val_grad(vn)
                if fn <= fv + 1e-4 * step * dg:
                    break
                step *= 0.5

            s, yk = vn - v, gn - g
            sy = float(s @ yk)
            if sy > 1e-14:
                if len(S) == m_hist:
                    S.pop(0); Y.pop(0); RHO.pop(0)
                S.append(s); Y.append(yk); RHO.append(1.0 / sy)

            v, fv, g = vn, fn, gn
            self.loss_history_.append(fv)
            if self.record_path:
                self.path_history_.append((float(v[-1]), v[:-1].copy()))
        return float(v[-1]), v[:-1]

    def fit(self, X, y):
        if self.optimizer not in ("bgd", "sgd", "lbfgs"):
            raise ValueError(f"Unsupported optimizer: {self.optimizer}")
        X = np.asarray(X, dtype=float)
        self.classes_, y_idx = np.unique(y, return_inverse=True)
        if len(self.classes_) != 2:
            raise ValueError("Binary classification only.")

        y_bin = y_idx.astype(float)
        n, d = X.shape

        b0, b = 0.0, np.zeros(d, dtype=float)
        self.loss_history_ = [self._loss(np.zeros(n), y_bin, b)]
        self.path_history_ = [(b0, b.copy())] if self.record_path else []

        if self.optimizer == "lbfgs":
            self.intercept_, self.coef_ = self._fit_lbfgs(X, y_bin)
            return self

        rng = np.random.default_rng(self.random_state) if self.optimizer == "sgd" else None
        bs = max(1, min(int(self.batch_size), n))

        for _ in range(self.n_iter):
            if self.optimizer == "bgd":
                b0, b = self._update(X, y_bin, b0, b)
            else:
                perm = rng.permutation(n)
                for s in range(0, n, bs):
                    mb = perm[s : s + bs]
                    b0, b = self._update(X[mb], y_bin[mb], b0, b)

            loss = self._loss(b0 + X @ b, y_bin, b)
            self.loss_history_.append(loss)
            if self.record_path:
                self.path_history_.append((b0, b.copy()))
            if abs(self.loss_history_[-2] - loss) < self.tol:
                break

        self.intercept_, self.coef_ = b0, b
        return self

    def predict_proba(self, X):
        p1 = self._sigmoid(self.intercept_ + np.asarray(X, dtype=float) @ self.coef_)
        return np.column_stack([1.0 - p1, p1])

    def predict(self, X):
        return self.classes_[(self.predict_proba(X)[:, 1] >= 0.5).astype(int)]

    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump(self, f)
        return path

    @staticmethod
    def load(path):
        with open(path, "rb") as f:
            return pickle.load(f)
