# PAPER_TRADING_BOT

### Systematic Options Trading, Volatility Forecasting & Quantitative Risk Management

<p align="left">
  <img src="https://img.shields.io/badge/Python-Quantitative%20Finance-3776AB?logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/Trading-Alpaca%20Paper%20Trading-512BD4" alt="Alpaca Paper Trading" />
  <img src="https://img.shields.io/badge/Models-GARCH%20%7C%20HAR--RV%20%7C%20HMM-6A5ACD" alt="Quantitative Models" />
  <img src="https://img.shields.io/badge/Research-Options%20%26%20Volatility-success" alt="Options and Volatility Research" />
  <img src="https://img.shields.io/badge/Deployment-Render-46E3B7" alt="Render Deployment" />
</p>

**A quantitative trading research and execution platform integrating volatility forecasting, market-regime classification, options alpha generation, portfolio optimization, and risk-constrained paper trading.**

**Author:** Jenil Paghdar<br>
**Institution:** Nirma University<br>
**Research Focus:** Quantitative Finance · Systematic Trading · Derivatives · Financial Machine Learning · Portfolio Risk

## Repository Layout and Local Setup

The repository root contains the application entry points and configuration. The main components are:

- `agent/`, `strategy/`, and `execution/` — trading cycle, portfolio construction, and order handling.
- `pricing_engine/` and `research/` — pricing models, risk tools, signals, and forecasts.
- `api/`, `data/`, and `backtest/` — HTTP API, market data, and historical backtesting.
- `tests/` — automated tests; `dashboard.html` — browser dashboard.

To run locally, install the dependencies, copy `.env.example` to `.env`, add paper-account credentials, and start the API:

```shell
python -m pip install -r requirements.txt
python cli.py serve
```

Run the test suite with `python -m pytest`. Local credentials, agent state, Python caches, and generated backtest output are excluded from Git.

---

## Live Application

**Explore the deployed application:**

### [Launch PAPER_TRADING_BOT](https://paper-trading-bot-b63h.onrender.com/)

The platform is deployed on Render and provides an interface for interacting with the quantitative trading application.

> This is a paper-trading research platform. Paper execution and simulated performance should not be interpreted as evidence of profitable live trading.

---

## 1. Project Overview

Financial markets exhibit changing volatility, non-stationary return distributions, regime transitions, and substantial execution costs. Strategies that perform well under static assumptions can deteriorate when market conditions change.

PAPER_TRADING_BOT is designed to investigate this problem through an integrated quantitative trading framework.

The system combines statistical volatility forecasting, hidden market-regime identification, options-market signal generation, expected-value estimation, portfolio-level risk constraints, and execution management.

Rather than relying on a single predictive model, the architecture combines multiple quantitative signals and risk-management mechanisms to construct a more disciplined trading workflow.

The central research question is:

> **Can regime-aware volatility forecasting and statistically validated options signals be combined with portfolio-level risk constraints to develop a more robust systematic trading framework?**

### Core Research Objectives

- Forecast realized volatility using statistical time-series models.
- Identify changing market conditions through probabilistic regime classification.
- Extract systematic signals from volatility, skew, and term-structure information.
- Evaluate signal quality using statistical validation and meta-labelling.
- Optimize option selection under portfolio-level Greek and tail-risk constraints.
- Evaluate trading decisions through chronological walk-forward testing.
- Incorporate transaction costs, capital utilization, and execution constraints.

---

## 2. Quantitative Research Architecture

The platform is organized around the following research pipeline:

```mermaid
flowchart TD
    A[Market Data] --> B[Data Processing and Feature Engineering]
    B --> C[Volatility Forecasting]
    B --> D[Market Regime Classification]
    C --> E[Quantitative Signal Generation]
    D --> E
    E --> F[Alpha and Expected Value Estimation]
    F --> G[Meta-Labelling and Signal Validation]
    G --> H[Options Selection and Optimization]
    H --> I[Portfolio Greek Constraints]
    I --> J[CVaR and Capital Risk Management]
    J --> K[Position Sizing]
    K --> L[Paper Execution]
    L --> M[Performance Monitoring and Research Analytics]
```

The architecture separates prediction, signal validation, portfolio construction, and execution so that individual components can be evaluated independently.

---

## 3. Quantitative Methodology

### 3.1 Volatility Forecasting

Volatility forecasting is a central component of the system.

The research framework incorporates statistical approaches for modelling conditional and realized volatility.

**GARCH-family modelling**

Generalized Autoregressive Conditional Heteroskedasticity models capture volatility clustering and time-varying conditional variance.

A standard GARCH(1,1) specification is:

\[
\sigma_t^2 = \omega + \alpha \epsilon_{t-1}^2 + \beta \sigma_{t-1}^2
\]

**HAR-RV modelling**

The Heterogeneous Autoregressive model of Realized Volatility captures volatility persistence across different investment horizons.

\[
RV_t = \beta_0
+ \beta_d RV_{t-1}
+ \beta_w \overline{RV}_{t-1:t-5}
+ \beta_m \overline{RV}_{t-1:t-22}
+ \epsilon_t
\]

These approaches provide complementary representations of volatility dynamics.

### 3.2 Market Regime Classification

The framework incorporates Hidden Markov Models (HMMs) for probabilistic market-regime classification.

The purpose is to distinguish market environments with different volatility and return characteristics.

Potential regime characteristics include:

- Low-volatility conditions.
- Elevated-volatility conditions.
- Volatility expansion.
- Volatility contraction.
- Unstable market conditions.

The resulting regime probabilities can condition signal selection and risk allocation rather than assuming that one strategy behaves consistently across all market environments.

### 3.3 Options Alpha Research

The system investigates systematic opportunities using multiple dimensions of options-market information.

The research framework considers:

- Implied-volatility levels.
- Volatility skew.
- Volatility term structure.
- Realized versus implied volatility.
- Regime-conditioned signal selection.

The objective is to identify potential volatility-related pricing opportunities while accounting for uncertainty and implementation constraints.

### 3.4 Meta-Labelling and Expected-Value Estimation

A predictive signal does not automatically imply an attractive trade.

The framework incorporates a secondary validation layer to assess whether a candidate signal has sufficient expected value to justify execution.

A conceptual expected-value expression is:

\[
EV =
P(\text{win}) \cdot E[\text{profit}\mid\text{win}]
-
P(\text{loss}) \cdot E[\text{loss}\mid\text{loss}]
-
C_{\text{execution}}
\]

Meta-labelling is used as an additional signal-quality assessment mechanism rather than treating every primary-model prediction as an executable trade.

### 3.5 Options Selection and Portfolio Optimization

The options-selection layer evaluates candidate positions subject to portfolio constraints.

The framework incorporates:

- Option-selection criteria.
- Strike optimization.
- Portfolio Greek exposure.
- Volatility-related signal strength.
- Capital utilization.
- Tail-risk constraints.

The purpose is to evaluate trades at the portfolio level rather than optimize each option independently.

### 3.6 CVaR-Based Risk Management

Conditional Value at Risk (CVaR) provides a tail-risk perspective beyond conventional volatility-based risk measures.

For a loss variable \(L\), CVaR can be represented, under a continuous-loss convention, as:

\[
CVaR_\alpha(L) = E[L \mid L \geq VaR_\alpha(L)]
\]

The framework uses tail-risk considerations alongside portfolio constraints to evaluate position sizing and capital allocation.

### 3.7 Portfolio Greek Constraints

Options positions create nonlinear exposure to underlying prices and volatility.

The portfolio risk layer considers the principal Greeks:

| Greek | Risk interpretation |
| ----- | -------------------------------- |
| Delta | Directional underlying exposure |
| Gamma | Sensitivity of delta |
| Vega  | Sensitivity to implied volatility |
| Theta | Time decay |
| Rho   | Interest-rate sensitivity |

These measures help evaluate how candidate positions change the portfolio's risk profile.

---

## 4. Statistical Validation and Backtesting

A central design principle is that predictive performance and trading performance are different quantities.

A model can produce accurate forecasts without generating economically meaningful trading returns.

The research framework therefore emphasizes multiple levels of evaluation.

### Chronological Walk-Forward Validation

Walk-forward validation evaluates models using chronological training and testing periods.

This is particularly important for financial time series, where random train-test splitting can introduce look-ahead bias.

### Deflated Sharpe Ratio

The Deflated Sharpe Ratio (DSR) addresses the impact of multiple testing and non-normal return distributions when evaluating investment strategies.

### Probability of Backtest Overfitting

The Probability of Backtest Overfitting (PBO) provides an additional framework for investigating whether a strategy's apparent historical performance is likely to result from excessive model selection.

### Additional Evaluation Metrics

| Metric | Purpose |
| ------------------- | -------------------------------------- |
| Sharpe Ratio | Risk-adjusted performance |
| Sortino Ratio | Downside-risk-adjusted performance |
| Maximum Drawdown | Peak-to-trough portfolio loss |
| CVaR | Expected tail loss |
| Win Rate | Proportion of profitable trades |
| Profit Factor | Gross profits relative to gross losses |
| Turnover | Trading activity |
| Capital Utilization | Capital efficiency |
| Greek Exposure | Derivatives portfolio risk |

The goal is to evaluate strategies beyond headline returns and investigate their robustness under changing market conditions.

---

## 5. Execution and Trading Infrastructure

The application incorporates paper-trading infrastructure through Alpaca integration.

The execution layer is designed to connect quantitative decisions with an operational trading workflow.

Key areas include:

- Paper-account execution.
- Order submission and reconciliation.
- Position monitoring.
- Portfolio exposure tracking.
- Trading decision logging.
- Risk-limit enforcement.
- Execution-cost awareness.

The distinction between research signals and executed paper orders is important: a theoretically attractive signal must still satisfy the execution and portfolio-risk constraints before it becomes a candidate trade.

---

## 6. Technology Stack

| Category | Technologies |
| ---------------------- | ------------------------------------ |
| Programming | Python |
| Numerical Computing | NumPy, Pandas |
| Statistical Modelling | SciPy, Statsmodels |
| Machine Learning | Scikit-learn |
| Volatility Forecasting | GARCH, HAR-RV |
| Regime Classification | Hidden Markov Models |
| Quantitative Research | Walk-Forward Validation, DSR, PBO |
| Risk Management | Portfolio Greeks, VaR, CVaR |
| Trading Infrastructure | Alpaca Paper Trading API |
| Deployment | Render |
| Visualization | Financial and statistical dashboards |

---

## 7. Research Design Principles

The project follows several principles that are particularly important in quantitative finance.

**Avoiding look-ahead bias**

Features and model decisions should use only information available at the relevant decision timestamp.

**Separating model fitting from evaluation**

Chronological holdout periods and walk-forward testing help distinguish genuine predictive information from in-sample optimization.

**Accounting for transaction costs**

A strategy's profitability should be evaluated after realistic execution-cost assumptions.

**Controlling portfolio-level risk**

Individual trade attractiveness should not override aggregate exposure constraints.

**Accounting for multiple testing**

DSR and PBO provide additional safeguards against overstating performance after extensive strategy experimentation.

**Maintaining reproducibility**

Model assumptions, data transformations, evaluation periods, and parameter choices should be documented so that experiments can be independently reviewed.

---

## 8. Limitations and Research Scope

This project is an evolving quantitative research and paper-trading platform.

The following distinctions are important:

1. Paper-trading execution is not equivalent to live-market execution.
2. Historical backtests depend on data quality, modelling assumptions, and transaction-cost estimates.
3. Reconstructed option prices should not be represented as actual historical option fills.
4. A high historical Sharpe ratio does not establish a persistent trading edge.
5. Regime classification and volatility forecasting are subject to model uncertainty.
6. Statistical validation methods reduce certain research biases but do not eliminate all forms of overfitting.
7. Performance metrics must be reported with their evaluation period, benchmark, and cost assumptions.

The project should therefore be evaluated as a quantitative research and engineering system rather than as a claim of guaranteed trading profitability.

---

## 9. Future Research Directions

Potential extensions include:

- Integration of historical strike-by-strike options quotes and bid-ask data.
- More extensive testing across different volatility regimes.
- Comparison of GARCH, HAR-RV, and machine-learning volatility forecasts.
- Improved uncertainty quantification for volatility predictions.
- Portfolio optimization under joint Greek and CVaR constraints.
- Robustness analysis across alternative execution-cost assumptions.
- Benchmarking against conventional systematic options strategies.
- Evaluation of model stability across multiple chronological holdout periods.

---

## 10. Live Deployment

**Application:** [PAPER_TRADING_BOT - Live Demo](https://paper-trading-bot-b63h.onrender.com/)

**Source Code:** [GitHub Repository](https://github.com/WoLfy15/PAPER_TRADING_BOT)

The deployed application provides an accessible demonstration of the project beyond its source-code implementation.

---

## 11. Author

**Jenil Paghdar**

Integrated B.Tech (Computer Science) + MBA
Nirma University, India

**Research Interests**

- Quantitative Research
- Financial Engineering
- Derivatives Pricing
- Stochastic Volatility
- Statistical Arbitrage
- Systematic Trading
- Portfolio Optimization
- Computational Finance

**Connect:**

- [GitHub](https://github.com/WoLfy15)
- [LinkedIn](https://www.linkedin.com/in/jenil-paghdar-ab6b12321/)
- [Live Application](https://paper-trading-bot-b63h.onrender.com/)

---

*This project is developed for academic research, quantitative experimentation, and paper-trading purposes. It does not constitute investment advice or establish a verified live trading performance record.*
