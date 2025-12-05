# Hidden Markov Model Implementation

A Python implementation of Hidden Markov Models (HMM) for regime identification in financial time series data.

## Project Structure

- `calvins_proj/src/` - Main source code
  - `baum_welch_implementation/` - HMM training algorithms
  - `real_world_modeling/` - Market data analysis
  - `utils/` - Utility functions and path configurations

## Getting Started

1. Create a virtual environment:
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   ```

2. Install dependencies:
   ```bash
   pip install numpy pandas matplotlib yfinance
   ```

3. Run the HMM analysis:
   ```bash
   python calvins_proj/src/real_world_modeling/hmm_data_loader.py
   ```

## Features

- Baum-Welch algorithm implementation
- Binary observation HMM for regime detection
- Market data integration with Yahoo Finance
- Forward-backward algorithm with numerical stability
- Log-likelihood monitoring for convergence

## Author

Calvin - Regime Identification Project