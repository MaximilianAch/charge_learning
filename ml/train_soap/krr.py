#!/usr/bin/env python3
import numpy as np
from scipy.linalg import cholesky, cho_solve
from sklearn.metrics.pairwise import rbf_kernel, linear_kernel
from sklearn.metrics import mean_absolute_error, mean_squared_error

class CustomKernelRidge:
    """
    Custom Kernel Ridge Regression using Cholesky decomposition

    Solves: α = (K + λI)^(-1) y
    Where K is the kernel matrix and λ is the regularization parameter
    """

    def __init__(self, lambda_reg=1.0, kernel='rbf', sigma=1.0):
        self.lambda_reg = lambda_reg  # regularization parameter (λ)
        self.kernel = kernel
        self.sigma = sigma  # RBF kernel bandwidth parameter (σ)

        # Will be set during fit
        self.X_train = None
        self.dual_coef_ = None  # α coefficients
        self.L_ = None  # Cholesky factor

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
        X = np.array(X)
        y = np.array(y)

        self.X_train = X.copy()
        n_samples = X.shape[0]

        # Step 1: Compute kernel matrix K(X, X)
        K = self._compute_kernel(X, X)
        print(f"Kernel matrix shape: {K.shape}")

        # Step 2: Add regularization λI
        K_reg = K + self.lambda_reg * np.eye(n_samples)
        print(f"Added regularization (lambda={self.lambda_reg})")

        # Step 3: Cholesky decomposition K_reg = L @ L.T
        print("Performing Cholesky decomposition...")
        try:
            L = cholesky(K_reg, lower=True)
            self.L_ = L
            print("Cholesky decomposition successful")
        except np.linalg.LinAlgError as e:
            print(f"Cholesky failed: {e}")
            print("Matrix might not be positive definite. Trying with larger regularization...")
            K_reg = K + (self.lambda_reg * 10) * np.eye(n_samples)
            L = cholesky(K_reg, lower=True)
            self.L_ = L
            print(f"Cholesky successful with increased regularization: {self.lambda_reg * 10}")

        # Step 4: Solve for α using Cholesky solver
        print("Solving for dual coefficients...")
        # cho_solve efficiently solves (L @ L.T) @ α = y
        self.dual_coef_ = cho_solve((L, True), y)

        print("Training completed!")
        return self

    def predict(self, X):
        """
        Make predictions using the fitted model

        Prediction: f(x) = Σ αᵢ K(xᵢ, x)
        """
        if self.dual_coef_ is None:
            raise ValueError("Model not fitted yet. Call fit() first.")

        X = np.array(X)

        # Compute kernel between test and training data
        K_test = self._compute_kernel(X, self.X_train)

        # Predictions: f(x) = K_test @ α
        predictions = K_test @ self.dual_coef_

        return predictions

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