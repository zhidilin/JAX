# Codebase Refactoring

This repository contains refactored implementations of two mathematical models:
- Gaussian Process Regression (GPR)
- Ornstein-Uhlenbeck (OU) Process

## Original vs Refactored Code

The original code was contained in two files (`GPR.py` and `OU.py`) with a procedural structure. The refactored code follows object-oriented principles and better software engineering practices.

## Files

- `GPR_refactored.py`: Object-oriented implementation of Gaussian Process Regression
- `OU_refactored.py`: Object-oriented implementation of Ornstein-Uhlenbeck process
- `GPR.py`: Original procedural implementation (preserved)
- `OU.py`: Original procedural implementation (preserved)

## Key Improvements

### Gaussian Process Regression
- Encapsulated in a `GaussianProcessRegressor` class
- Supports both RBF and ARD kernels
- Clean separation of concerns (fit/predict methods)
- Better documentation and type hints
- Modular design for easier testing and extension

### Ornstein-Uhlenbeck Process
- Encapsulated in an `OrnsteinUhlenbeckProcess` class
- Parameter validation and error handling
- Method for calculating theoretical marginal distributions
- Improved plotting functionality

## Usage

To run the Gaussian Process Regression example:
```bash
python GPR_refactored.py
```

To run the Ornstein-Uhlenbeck Process example:
```bash
python OU_refactored.py
```