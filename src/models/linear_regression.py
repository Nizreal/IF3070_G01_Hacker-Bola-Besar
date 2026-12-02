import numpy as np


class LinearRegression:
    def __init__(self, regularization=None, alpha=0.0, n_iterations=50000, tol=1e-6):
        if regularization not in (None, "l1", "l2"):
            raise ValueError("Regularization harus None, 'l1', atau 'l2'")

        if not isinstance(n_iterations, (int, np.integer)) or n_iterations < 1:
            raise ValueError("Jumlah iterasi harus bilangan bulat positif")

        if not np.isfinite(alpha) or alpha < 0:
            raise ValueError("Alpha tidak boleh negatif")

        self.n_iterations = n_iterations
        self.regularization = regularization
        self.alpha = alpha
        if not np.isfinite(tol) or tol <= 0:
            raise ValueError("Toleransi harus positif")
        self.tol = tol
        self.n_iter_ = 0
        self.converged_ = False
        self.gradient_norm_ = np.nan
        self.weights = None
        self.bias = None
        self.loss_history = []

    @staticmethod
    def _training_arrays(X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)

        if y.ndim == 2 and y.shape[1] == 1:
            y = y.ravel()

        if X.ndim != 2 or y.ndim != 1 or len(X) != len(y) or X.size == 0:
            raise ValueError("Dimensi X dan y tidak sesuai")

        if not np.isfinite(X).all() or not np.isfinite(y).all():
            raise ValueError("Data masih mengandung NaN atau infinity")

        return X, y

    def fit(self, X, y):
        X, y = self._training_arrays(X, y)

        # Pada data terpusat, bias terbaik selalu rata-rata y dikurangi rata-rata X @ w.
        x_mean, y_mean = X.mean(axis=0), y.mean()
        X, y = X - x_mean, y - y_mean

        # Gradien batch X.T @ (X @ w - y) / n sama dengan gram @ w - xy.
        gram = X.T @ X / len(y)
        xy = X.T @ y / len(y)
        if self.regularization == "l2":
            gram[np.diag_indices_from(gram)] += self.alpha

        # Nilai eigen terbesar menentukan langkah gradien yang stabil (optimizer auto).
        step = 1 / max(np.linalg.eigvalsh(gram)[-1], np.finfo(float).eps)
        l1 = self.alpha if self.regularization == "l1" else 0.0

        # Mulai dari bobot nol. Bias diperoleh kembali sesudah pelatihan.
        w = np.zeros(X.shape[1])
        point = w.copy()
        momentum = 1.0
        initial_loss = np.mean(y**2) / 2
        self.loss_history = [float(initial_loss)]
        for iteration in range(1, self.n_iterations + 1):
            gradient = gram @ point - xy
            candidate = point - step * gradient
            # Langkah proksimal L1 mengecilkan bobot menuju nol.
            if l1:
                candidate = np.sign(candidate) * np.maximum(abs(candidate) - step * l1, 0)
            grad_new = gram @ candidate - xy
            # Bentuk kuadratik ini sama dengan setengah MSE ditambah penalti.
            loss = initial_loss + candidate @ (grad_new - xy) / 2 + l1 * abs(candidate).sum()
            if not np.isfinite(loss):
                raise FloatingPointError("Loss tidak finite")
            # Ulangi langkah tanpa momentum bila ekstrapolasi menaikkan loss.
            if loss > self.loss_history[-1] + 1e-12 and momentum > 1:
                point, momentum = w, 1.0
                continue
            self.loss_history.append(float(loss))
            # Di bobot nol, syarat optimal L1 adalah |gradien| <= alpha.
            residual = np.where(
                candidate != 0,
                grad_new + l1 * np.sign(candidate),
                np.maximum(abs(grad_new) - l1, 0),
            )
            self.gradient_norm_ = float(abs(residual).max())
            old_w, w = w, candidate
            if self.gradient_norm_ <= self.tol:
                break
            # Momentum FISTA memakai arah dua iterasi terakhir.
            # Acuan: Beck & Teboulle (2009), https://doi.org/10.1137/080716542
            next_momentum = (1 + np.sqrt(1 + 4 * momentum**2)) / 2
            point = w + (momentum - 1) / next_momentum * (w - old_w)
            momentum = next_momentum
            
        self.n_iter_ = iteration
        self.converged_ = self.gradient_norm_ <= self.tol
        self.weights = w
        self.bias = float(y_mean - x_mean @ w)
        return self

    def predict(self, X):
        if self.weights is None or self.bias is None:
            raise ValueError("Model belum dilatih atau dimuat")

        X = np.asarray(X, dtype=float)

        if X.ndim != 2 or X.shape[1] != len(self.weights):
            raise ValueError("Jumlah fitur tidak sesuai dengan model")

        if not np.isfinite(X).all():
            raise ValueError("Input prediksi mengandung NaN atau infinity")

        return X @ self.weights + self.bias

    def save(self, path):
        # Simpan parameter terlatih dan hyperparameter tanpa pickle.
        if self.weights is None or self.bias is None:
            raise ValueError("Model belum dilatih")
        with open(path, "wb") as file:
            np.savez(
                file,
                weights=self.weights,
                bias=self.bias,
                learning_rate="auto",
                n_iterations=self.n_iterations,
                regularization=self.regularization or "none",
                alpha=self.alpha,
                loss_history=self.loss_history,
                tol=self.tol,
                n_iter=self.n_iter_,
                gradient_norm=self.gradient_norm_,
                converged=self.converged_,
            )

    def load(self, path):
        # Bisa dipakai seperti LinearRegression().load(path).
        with np.load(path, allow_pickle=False) as data:
            reg = str(data["regularization"].item())
            self.__init__(
                regularization=None if reg == "none" else reg,
                alpha=float(data["alpha"]),
                n_iterations=int(data["n_iterations"]),
                tol=float(data.get("tol", 1e-6)),
            )
            self.weights = data["weights"].copy()
            self.bias = float(data["bias"].item())
            self.loss_history = data["loss_history"].tolist()
            self.n_iter_ = int(data.get("n_iter", len(self.loss_history) - 1))
            self.gradient_norm_ = float(data.get("gradient_norm", np.nan))
            self.converged_ = bool(data.get("converged", False))
        return self
