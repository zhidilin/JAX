"""
Refactored Ornstein-Uhlenbeck Process Implementation

This module implements the Ornstein-Uhlenbeck stochastic process with visualization capabilities.
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm


class OrnsteinUhlenbeckProcess:
    """
    Ornstein-Uhlenbeck Process implementation
    """
    
    def __init__(self, theta=0.5, mu=0, sigma=1, x0_mean=10, x0_std=np.sqrt(10)):
        """
        Initialize the OU process parameters
        
        Args:
            theta: Rate of mean reversion
            mu: Long-term mean
            sigma: Volatility parameter
            x0_mean: Mean of initial value distribution
            x0_std: Standard deviation of initial value distribution
        """
        self.theta = theta
        self.mu = mu
        self.sigma = sigma
        self.x0_mean = x0_mean
        self.x0_std = x0_std
    
    def simulate(self, x0, dt, num_steps, num_samples=1000):
        """
        Simulate the OU process
        
        Args:
            x0: Initial values (or number of samples to generate initial values)
            dt: Time step
            num_steps: Number of time steps to simulate
            num_samples: Number of sample paths
            
        Returns:
            Simulated paths (time_steps, num_samples)
        """
        # Handle initial value specification
        if isinstance(x0, (int, float)):
            x0 = np.full(num_samples, x0)
        elif isinstance(x0, (list, np.ndarray)):
            if len(x0) != num_samples:
                raise ValueError(f"Length of x0 ({len(x0)}) must match num_samples ({num_samples})")
        else:
            # Generate random initial values from normal distribution
            x0 = np.random.normal(self.x0_mean, self.x0_std, num_samples)
        
        # Initialize the process
        X = np.zeros((num_steps, num_samples))
        X[0] = x0
        
        # Simulate the process using Euler-Maruyama method
        for t in range(1, num_steps):
            dX = self.theta * (self.mu - X[t - 1]) * dt + \
                 self.sigma * np.sqrt(dt) * np.random.normal(size=num_samples)
            X[t] = X[t - 1] + dX
        
        return X
    
    def theoretical_marginal_params(self, t):
        """
        Calculate theoretical marginal distribution parameters at time t
        
        Args:
            t: Time point
            
        Returns:
            Tuple of (mean, variance) at time t
        """
        alpha_t = np.exp(-self.theta * t)
        mean_t = alpha_t * self.x0_mean + (1 - alpha_t) * self.mu
        var_t = alpha_t**2 * self.x0_std**2 + \
                (self.sigma**2 / (2 * self.theta)) * (1 - np.exp(-2 * self.theta * t))
        return mean_t, var_t
    
    def plot_distribution_comparison(self, X, time_steps, bins=20, dt=0.03):
        """
        Plot comparison between empirical and theoretical distributions at specified time steps
        
        Args:
            X: Simulated process (time_steps, num_samples)
            time_steps: List of time steps to plot
            bins: Number of histogram bins
            dt: Time step size
        """
        fig, axes = plt.subplots(1, len(time_steps), figsize=(3*len(time_steps), 5))
        
        if len(time_steps) == 1:
            axes = [axes]
        
        for i, t in enumerate(time_steps):
            ax = axes[i]
            
            # Plot histogram of empirical distribution
            ax.hist(X[t], bins=bins, density=True, alpha=0.6, color='g', label='Empirical')
            
            # Calculate theoretical parameters
            mu_t, var_t = self.theoretical_marginal_params(t * dt)
            
            # Plot theoretical density
            x_range = np.linspace(X[t].min(), X[t].max(), 100)
            ax.plot(x_range, norm.pdf(x_range, mu_t, np.sqrt(var_t)), 
                   'r-', lw=2, label='Theoretical')
            
            ax.set_title(f'Distribution at t={t}')
            ax.set_xlabel('X_t')
            ax.set_ylabel('Density')
            ax.legend()
        
        plt.tight_layout()
        plt.show()


def main():
    """
    Main function demonstrating the usage of the refactored OU process implementation
    """
    # Parameters
    theta = 0.5
    mu = 0
    sigma = 1
    x0_mean = 10
    x0_std = np.sqrt(10)
    time_steps = [10, 40, 60, 80, 100, 150, 200, 1000]
    num_samples = 1000
    dt = 0.03
    
    # Create OU process instance
    ou_process = OrnsteinUhlenbeckProcess(theta, mu, sigma, x0_mean, x0_std)
    
    # Simulate the process
    num_steps = max(time_steps) + 1
    X = ou_process.simulate(x0=None, dt=dt, num_steps=num_steps, num_samples=num_samples)
    
    print(f"Simulated OU process shape: {X.shape}")
    print(f"Mean at t=0: {X[0].mean():.3f}, Expected: {x0_mean}")
    print(f"Std at t=0: {X[0].std():.3f}, Expected: {x0_std}")
    
    # Plot distribution comparison
    ou_process.plot_distribution_comparison(X, time_steps[:4], dt=dt)  # Show first 4 time steps
    
    # Show convergence to theoretical long-term mean and variance
    final_mean = X[-1].mean()
    final_var = X[-1].var()
    theoretical_mean = mu
    theoretical_var = sigma**2 / (2 * theta)
    
    print(f"\nConvergence analysis:")
    print(f"Final empirical mean: {final_mean:.3f}, Theoretical mean: {theoretical_mean:.3f}")
    print(f"Final empirical var: {final_var:.3f}, Theoretical var: {theoretical_var:.3f}")


if __name__ == "__main__":
    main()