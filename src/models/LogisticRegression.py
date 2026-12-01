import numpy as np

class LogisticRegression:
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
        elif self.penalty == "l1":
            return neg_lcl + self.lam * float(np.abs(b).sum())
        elif self.penalty == "l2":
            return neg_lcl + 0.5 * self.lam * float(b @ b)
        elif self.penalty == "elasticnet":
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

    def fit(self, X, y):
        if self.optimizer not in ("bgd", "sgd"):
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
            np.savez(f, coef=self.coef_, intercept=self.intercept_, classes=self.classes_, loss_history=self.loss_history_)
        return path

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as d:
            m = cls()
            m.coef_ = np.asarray(d["coef"], dtype=float)
            m.intercept_ = float(d["intercept"])
            m.classes_ = np.asarray(d["classes"])
            m.loss_history_ = [float(v) for v in np.asarray(d["loss_history"], dtype=float)]
        return m