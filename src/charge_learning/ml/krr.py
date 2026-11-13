#!/usr/bin/env python3
import numpy as np
from numba import njit, prange
from scipy.linalg import cholesky, cho_solve
from sklearn.metrics.pairwise import rbf_kernel, linear_kernel
from sklearn.metrics import mean_absolute_error, mean_squared_error

@njit(parallel=True)
def _rbf_predict(gram, x_sq, y_sq, gamma, alpha):
    out = np.empty(gram.shape[0])
    for i in prange(gram.shape[0]):
        total = 0.0
        for j in range(gram.shape[1]):
            total += alpha[j] * np.exp(-gamma * max(x_sq[i] + y_sq[j] - 2.0 * gram[i, j], 0.0))
        out[i] = total
    return out


@njit(parallel=True)
def _gather_columns(X, columns):
    out = np.empty((X.shape[0], columns.size))
    for i in prange(X.shape[0]):
        for j in range(columns.size):
            out[i, j] = X[i, columns[j]]
    return out


def l2_normalise(X):
    return X / np.linalg.norm(X, axis=1, keepdims=True)


class CustomKernelRidge:
    """
    Custom Kernel Ridge Regression using Cholesky decomposition

    Solves: α = (K + λI)^(-1) y
    Where K is the kernel matrix and λ is the regularization parameter
    normalize: L2-normalise each feature vector (row) before the kernel
    centre: fit the targets minus their training mean and add the mean back to predictions
    """

    def __init__(self, lambda_reg=1.0, kernel='rbf', sigma=1.0, normalize=True, centre=True):
        self.lambda_reg = lambda_reg
        self.kernel = kernel
        self.sigma = sigma
        self.normalize = normalize
        self.centre = centre

        self.y_mean = 0.0
        self.X_train = None
        self.X_train_sq_norms = None
        self.dual_coef_ = None
        self._columns_key = None
        self._X_train_columns = None

    def _compute_kernel(self, X, Y=None):
        """Compute kernel matrix K(X, Y)"""
        if self.kernel == 'rbf':
            return rbf_kernel(X, Y, gamma=self.sigma)
        elif self.kernel == 'linear':
            return linear_kernel(X, Y)
        else:
            raise ValueError(f"Unknown kernel: {self.kernel}")

    def fit(self, X, y):
        """
        Fit the kernel ridge regression model using Cholesky decomposition

        Steps:
        1. Compute kernel matrix K = K(X, X)
        2. Add regularization: K_reg = K + λI
        3. Cholesky decomposition: K_reg = L @ L.T
        4. Solve for α: α = (K_reg)^(-1) @ y using Cholesky solver
        """
        print("Computing kernel matrix...")
        X = np.asarray(X, dtype=np.float64)
        if self.normalize:
            X = l2_normalise(X)
        y = np.asarray(y)
        self.y_mean = float(y.mean()) if self.centre else 0.0
        y = y - self.y_mean

        self.X_train = X
        self.X_train_sq_norms = np.einsum('ij,ij->i', X, X)
        n_samples = X.shape[0]

        K = self._compute_kernel(X, X)
        print(f"Kernel matrix shape: {K.shape}")

        K.flat[::n_samples + 1] += self.lambda_reg
        print(f"Added regularization (lambda={self.lambda_reg})")

        print("Performing Cholesky decomposition...")
        try:
            L = cholesky(K, lower=True, overwrite_a=True)
            print("Cholesky decomposition successful")
        except np.linalg.LinAlgError as e:
            print(f"Cholesky failed: {e}")
            print("Matrix might not be positive definite. Trying with larger regularization...")
            K = self._compute_kernel(X, X)
            K.flat[::n_samples + 1] += self.lambda_reg * 10
            L = cholesky(K, lower=True, overwrite_a=True)
            print(f"Cholesky successful with increased regularization: {self.lambda_reg * 10}")

        print("Solving for dual coefficients...")
        self.dual_coef_ = cho_solve((L, True), y)

        print("Training completed!")
        return self

    def _train_columns(self, columns):
        if columns is None:
            return self.X_train
        key = columns.tobytes()
        if key != self._columns_key:
            self._X_train_columns = None
            self._X_train_columns = _gather_columns(self.X_train, columns)
            self._columns_key = key
        return self._X_train_columns

    def _predict_batch(self, X, X_train):
        if self.normalize:
            X = l2_normalise(X)
        sq_norms = np.einsum('ij,ij->i', X, X)
        if not np.isfinite(sq_norms).all():
            raise ValueError("Input contains NaN or infinity.")
        gram = X @ X_train.T
        if self.kernel == 'linear':
            return gram @ self.dual_coef_
        return _rbf_predict(gram, sq_norms, self.X_train_sq_norms, self.sigma, self.dual_coef_)

    def predict(self, X, batch_size=5000, columns=None):
        """columns: training-feature columns of X, when all other features of X are exactly zero (normalisation stays exact)"""
        if self.dual_coef_ is None:
            raise ValueError("Model not fitted yet. Call fit() first.")

        X = np.asarray(X, dtype=np.float64)
        n_test = len(X)
        predictions = np.empty(n_test, dtype=np.float64)
        X_train = self._train_columns(columns)

        for start in range(0, n_test, batch_size):
            end = min(start + batch_size, n_test)
            predictions[start:end] = self._predict_batch(X[start:end], X_train)

        return predictions + self.y_mean

    def score(self, X, y):
        """Compute R² score"""
        y_pred = self.predict(X)
        ss_res = np.sum((y - y_pred) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        return 1 - (ss_res / ss_tot)

def test_custom_krr():
    """Test the custom implementation with a small dataset"""
    print("=== Testing Custom Kernel Ridge Regression ===")

    # Generate synthetic data
    np.random.seed(42)
    n_samples = 100
    X = np.random.randn(n_samples, 5)
    y = np.sum(X**2, axis=1) + 0.1 * np.random.randn(n_samples)

    # Split data
    split_idx = int(0.8 * n_samples)
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]

    # Test both kernels
    for kernel in ['linear', 'rbf']:
        print(f"\n--- Testing {kernel} kernel ---")

        if kernel == 'rbf':
            model = CustomKernelRidge(lambda_reg=1e-3, kernel='rbf', sigma=0.1)
        else:
            model = CustomKernelRidge(lambda_reg=1e-3, kernel='linear')

        # Fit model
        model.fit(X_train, y_train)

        # Make predictions
        y_pred = model.predict(X_test)

        # Evaluate
        mae = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        r2 = model.score(X_test, y_test)

        print(f"MAE: {mae:.4f}")
        print(f"RMSE: {rmse:.4f}")
        print(f"R²: {r2:.4f}")

        print(f"Example predictions vs true:")
        for i in range(5):
            print(f"  Pred: {y_pred[i]:.3f}, True: {y_test[i]:.3f}")

if __name__ == "__main__":
    test_custom_krr()