"""
Refactored Gaussian Process Regression Implementation

This module implements Gaussian Process Regression using JAX for efficient computation.
"""
import functools
import jax
import jax.numpy as jnp
from jax.example_libraries import optimizers
import numpy as np
from scipy.stats import multivariate_normal as scio_mvn
import scipy.stats as stats
import logging
import matplotlib.pyplot as plt

# Set up logging
logger = logging.getLogger()
logger.setLevel(logging.INFO)

plt.style.use(['seaborn-v0_8-paper'])


class GaussianProcessRegressor:
    """
    Gaussian Process Regressor implementation with JAX
    """
    
    def __init__(self, kernel_type='rbf', likelihood_noise=0.01):
        """
        Initialize the Gaussian Process Regressor
        
        Args:
            kernel_type: Type of kernel to use ('rbf' or 'ard')
            likelihood_noise: Noise parameter for likelihood
        """
        self.kernel_type = kernel_type
        self.likelihood_noise = likelihood_noise
        self.X_train = None
        self.y_train = None
        self.params = None
        self.L = None
        self.alpha = None
        
    def sqeuclidean_distance(self, x, y):
        """Calculate squared Euclidean distance between two points"""
        return jnp.sum((x-y)**2)
    
    def rbf_kernel(self, params, x, y):
        """Radial Basis Function kernel"""
        return jnp.exp(-params['gamma'] * self.sqeuclidean_distance(x, y))
    
    def ard_kernel(self, params, x, y):
        """Automatic Relevance Determination kernel"""
        x_scaled = x / params['length_scale']
        y_scaled = y / params['length_scale']
        return params['var_f'] * jnp.exp(-self.sqeuclidean_distance(x_scaled, y_scaled))
    
    def gram_matrix(self, kernel_func, params, x, y):
        """Compute the Gram matrix using the specified kernel function"""
        return jax.vmap(lambda x1: jax.vmap(lambda y1: kernel_func(params, x1, y1))(y))(x)
    
    def zero_mean(self, x):
        """Zero mean function"""
        return jnp.zeros(x.shape[0])
    
    def fit(self, X, y):
        """
        Fit the Gaussian Process model to training data
        
        Args:
            X: Training inputs (N, D)
            y: Training outputs (N, 1)
        """
        self.X_train = X
        self.y_train = y
        
        # Initialize parameters based on kernel type
        if self.kernel_type == 'rbf':
            self.params = {
                'gamma': 1.0,
                'var_f': 1.0,
                'likelihood_noise': self.likelihood_noise,
            }
            self.cov_func = functools.partial(self.gram_matrix, self.rbf_kernel)
        elif self.kernel_type == 'ard':
            self.params = {
                'length_scale': 1.0,
                'var_f': 1.0,
                'likelihood_noise': self.likelihood_noise,
            }
            self.cov_func = functools.partial(self.gram_matrix, self.ard_kernel)
        
        # Compute the kernel matrix
        K = self.cov_func(self.params, X, X)
        K += (self.params["likelihood_noise"] + 1e-6) * jnp.eye(K.shape[0])
        
        # Perform Cholesky decomposition
        self.L = jax.scipy.linalg.cho_factor(K, lower=True)
        self.alpha = jax.scipy.linalg.cho_solve(self.L, y)
        
        return self
    
    def predict(self, X_new, return_variance=False, return_covariance=False):
        """
        Make predictions on new data
        
        Args:
            X_new: New input points (M, D)
            return_variance: Whether to return marginal variances
            return_covariance: Whether to return full covariance matrix
            
        Returns:
            Predictions and optionally variances/covariances
        """
        if self.X_train is None or self.y_train is None:
            raise ValueError("Model must be fitted before making predictions")
        
        # Compute cross-covariance between new points and training points
        KxX = self.cov_func(self.params, X_new, self.X_train)
        
        # Compute predictive mean
        mu_y = jnp.dot(KxX, self.alpha)
        
        # Compute predictive covariance
        Kxx = self.cov_func(self.params, X_new, X_new)
        v = jax.scipy.linalg.cho_solve((self.L[0], True), KxX.T)
        cov_y = Kxx - jnp.dot(KxX, v)
        
        result = (mu_y,)
        
        if return_covariance:
            result += (cov_y,)
        
        if return_variance:
            var_y = jnp.diag(cov_y)
            result += (var_y,)
        
        return result if len(result) > 1 else result[0]
    
    def sample_functions(self, X_new, n_functions=10):
        """
        Sample functions from the GP prior or posterior
        
        Args:
            X_new: Input points to sample at
            n_functions: Number of functions to sample
            
        Returns:
            Samples from the GP
        """
        mu_y, cov_y = self.predict(X_new, return_covariance=True)
        cov_y_ = cov_y + 1e-6 * jnp.eye(cov_y.shape[0])  # Make positive definite
        
        # Generate samples
        key = jax.random.PRNGKey(0)
        y_samples = scio_mvn.rvs(mean=mu_y.squeeze(), cov=cov_y_, size=n_functions)
        
        return y_samples


def generate_data(N=30, sigma_obs=0.15, N_test=400):
    """
    Generate synthetic data for testing
    
    Args:
        N: Number of training points
        sigma_obs: Observation noise
        N_test: Number of test points
        
    Returns:
        Training and test data
    """
    np.random.seed(0)
    X = jnp.linspace(-1, 1, N)
    Y = X + 0.2 * jnp.power(X, 3.0) + 0.5 * jnp.power(0.5 + X, 2.0) * jnp.sin(4.0 * X)
    Y += sigma_obs * np.random.randn(N)
    Y -= jnp.mean(Y)
    Y /= jnp.std(Y)

    assert X.shape == (N,)
    assert Y.shape == (N,)

    X_test = jnp.linspace(-1.2, 1.2, N_test)

    return X[:, None], Y[:, None], X_test[:, None]


def plot_gp_samples(gp_model, X, y, X_test, n_samples=5):
    """
    Plot samples from the GP model
    
    Args:
        gp_model: Fitted GaussianProcessRegressor
        X: Training inputs
        y: Training outputs
        X_test: Test inputs
        n_samples: Number of samples to plot
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Plot training data
    ax.scatter(X, y, c='red', label='Training data', zorder=5)
    
    # Get predictions
    mu_pred, var_pred = gp_model.predict(X_test, return_variance=True)
    
    # Plot predictive mean and uncertainty
    uncertainty = 1.96 * jnp.sqrt(var_pred)
    ax.plot(X_test, mu_pred, label='Predictive mean', color='blue')
    ax.fill_between(
        X_test.squeeze(), 
        mu_pred.squeeze() - uncertainty, 
        mu_pred.squeeze() + uncertainty, 
        alpha=0.2, 
        color='blue',
        label='95% confidence interval'
    )
    
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_title('Gaussian Process Regression')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()


def main():
    """
    Main function demonstrating the usage of the refactored GP implementation
    """
    # Generate data
    X, y, X_test = generate_data()
    
    # Create and fit the model
    gp_model = GaussianProcessRegressor(kernel_type='rbf', likelihood_noise=0.01)
    gp_model.fit(X, y)
    
    # Make predictions
    mu_pred, cov_pred, var_pred = gp_model.predict(X_test, return_variance=True, return_covariance=True)
    
    print(f"Predictive mean shape: {mu_pred.shape}")
    print(f"Predictive covariance shape: {cov_pred.shape}")
    print(f"Predictive variance shape: {var_pred.shape}")
    
    # Plot results
    plot_gp_samples(gp_model, X, y, X_test)
    
    # Sample functions from the posterior
    samples = gp_model.sample_functions(X_test[:50], n_functions=3)
    print(f"Sampled functions shape: {samples.shape}")


if __name__ == "__main__":
    main()