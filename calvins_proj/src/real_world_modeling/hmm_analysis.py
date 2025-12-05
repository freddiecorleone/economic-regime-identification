from hmmlearn.hmm import GaussianHMM
from pathlib import Path
import pandas as pd
import sqlite3
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from hmm_data_loader import load_market_data
from matplotlib.patches import Patch

def _runs_from_bool(mask_index, mask_values):
    """Return contiguous (start, end) timestamp spans where mask is True."""
    spans = []
    if len(mask_values) == 0:
        return spans
    start = None
    for i, on in enumerate(mask_values):
        if on and start is None:
            start = mask_index[i]
        if not on and start is not None:
            spans.append((start, mask_index[i]))
            start = None
    if start is not None:  # ran to the end
        spans.append((start, mask_index[-1]))
    return spans


def load_hmm_sqlite_db(
                     table_name: str = "market_data") -> pd.DataFrame:
    """
    Load a DataFrame from a SQLite database file.
    """
    data_dir = Path(__file__).resolve().parents[2] / "data" / "spy_market_data.db"
    conn = sqlite3.connect(str(data_dir))
    df = pd.read_sql(f"SELECT * FROM {table_name}", conn)
    conn.close()
    return df





def _state_cov(model, k):
    """Return the covariance matrix for state k as a 2D array."""
    ct = model.covariance_type
    d = model.means_.shape[1]

    if ct == 'full':
        cov = model.covars_[k]                          # (d, d)
    elif ct == 'diag':
        cov = np.diag(np.asarray(model.covars_[k]).ravel())  # (d,) -> (d,d)
    elif ct == 'spherical':
        s = float(model.covars_[k])                     # scalar
        cov = np.eye(d) * s
    elif ct == 'tied':
        cov = model.covars_                             # shared (d, d)
    else:
        raise ValueError(f"Unknown covariance_type: {ct}")
    return np.atleast_2d(cov)

def print_hmm_params(model):
    K = model.n_components
    d = model.means_.shape[1]

    print(f"\n=== HMM with {K} hidden states ({d}-dimensional, cov='{model.covariance_type}') ===\n")

    # π (start probabilities)
    print("Initial state probabilities (π):")
    for k, p in enumerate(model.startprob_):
        print(f"  State {k}: {p:.6f}")
    print()

    # A (transition matrix)
    print("Transition matrix (A):")
    dfA = pd.DataFrame(
        model.transmat_,
        index=[f"from_{i}" for i in range(K)],
        columns=[f"to_{j}" for j in range(K)]
    )
    print(dfA.round(6))
    print()

    # Emissions
    for k in range(K):
        mu_k = model.means_[k]
        cov_k = _state_cov(model, k)
        if d == 1:
            mean_scalar = float(mu_k[0])
            var_scalar  = float(cov_k[0, 0])
            print(f"State {k}:")
            print(f"  Mean μ_{k} = {mean_scalar:.8f}")
            print(f"  Variance σ²_{k} = {var_scalar:.8f}")
        else:
            print(f"State {k}:")
            print(f"  Mean μ_{k} = {np.round(mu_k, 8)}")
            print(f"  Covariance Σ_{k} =\n{np.round(cov_k, 8)}")
        print()

def plot_hmm_regimes(
    df_out: pd.DataFrame,
    crisis_state: int | None = 1,
    crisis_prob_col: str | None = None,
    title_prefix: str = "S&P 500"
):
    """
    df_out: DataFrame with DatetimeIndex and columns:
            'Close', 'state', and p_state* columns (e.g., 'p_state0','p_state1')
    crisis_state: if None, infer which label is crisis (higher |Return| / vol or lower mean return).
                  If int (0 or 1), force that label to be crisis.
    crisis_prob_col: name of posterior crisis-probability column to plot.
                     If None, auto-pick 'p_state1' if crisis is 1 else 'p_state0'.
    """

    # --- basic checks ---
    assert 'Close' in df_out and 'state' in df_out, "df_out must have Close and state columns"
    idx = pd.to_datetime(df_out.index)
    dfp = df_out.copy()
    dfp.index = idx

    # --- ensure integer states ---
    dfp['state'] = dfp['state'].astype(int)

    # --- infer which label is 'crisis' if not provided ---
    if crisis_state is None:
        # Heuristic: crisis has lower mean return (if available) OR higher volume/variance proxy if you added those.
        # Fallback: the label with the larger fraction of extreme |Return| days (if Return present).
        if 'Return' in dfp:
            by = dfp.groupby('state')['Return'].agg(['mean','std'])
            crisis_state = int((by['mean'].idxmin()))  # more negative mean → crisis
        else:
            # fallback just picks the rarer state as crisis
            crisis_state = int(dfp['state'].value_counts().idxmin())

    # --- choose crisis probability column if not specified ---
    if crisis_prob_col is None:
        crisis_prob_col = f"p_state{crisis_state}"
        if crisis_prob_col not in dfp.columns:
            # try the other naming
            other = f"p_state{1-crisis_state}"
            if other in dfp.columns:
                crisis_prob_col = other
            else:
                raise ValueError("Could not find posterior probability column (e.g., 'p_state0' or 'p_state1').")


    # --- build masks and contiguous spans for shading ---
    crisis_mask = (dfp['state'] == crisis_state).values
    calm_mask   = ~crisis_mask
    crisis_spans = _runs_from_bool(dfp.index.values, crisis_mask)
    calm_spans   = _runs_from_bool(dfp.index.values, calm_mask)

    # --- Price panel with shaded regimes ---
    fig1, ax1 = plt.subplots(figsize=(12, 4))
    ax1.plot(dfp.index, dfp['Close'], color='black', lw=1.2, label=f"{title_prefix}")

    # Shading
    for s, e in calm_spans:
        ax1.axvspan(pd.to_datetime(s), pd.to_datetime(e), color='lightblue', alpha=0.25)
    for s, e in crisis_spans:
        ax1.axvspan(pd.to_datetime(s), pd.to_datetime(e), color='lightcoral', alpha=0.25)

    # Year ticks
    ax1.xaxis.set_major_locator(mdates.YearLocator(2))
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax1.set_title(f"{title_prefix} Price with HMM-Inferred Regimes")
    ax1.set_ylabel("Price")
    ax1.grid(True, linestyle="--", alpha=0.35)

    # Legend patches
    legend_patches = [
        Patch(facecolor='lightblue', edgecolor='none', alpha=0.25, label="Calm state"),
        Patch(facecolor='lightcoral', edgecolor='none', alpha=0.25, label="Crisis state"),
    ]
    ax1.legend(handles=[Patch(color='black', label=title_prefix, alpha=1, linewidth=0)] + legend_patches, loc="upper left")

    # --- Event annotations (edit dates/text as you like) ---
    events = {
        "GFC": "2008-09-15",                # Lehman
        "Eurozone stress": "2011-08-08",    # US downgrade week / EZ turmoil
        "COVID crash": "2020-03-16",
        "Inflation bear": "2022-06-13",
    }
    for label, d in events.items():
        dts = pd.to_datetime(d)
        if dfp.index.min() <= dts <= dfp.index.max():
            ax1.axvline(dts, color='gray', linestyle=':', alpha=0.6)
            # find nearest Close value for vertical placement of annotation
            nearest_idx = dfp.index.get_indexer([dts], method='nearest')[0]
            y_val = dfp['Close'].iloc[nearest_idx]
            ax1.annotate(
                label,
                xy=(dts, y_val),
                xytext=(10, 12),
                textcoords='offset points',
                fontsize=9,
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="gray", alpha=0.7),
                arrowprops=dict(arrowstyle='-', color='gray', alpha=0.6)
            )


    fig1.autofmt_xdate()

    # --- Posterior crisis probability panel ---
    fig2, ax2 = plt.subplots(figsize=(12, 2.8))
    ax2.plot(dfp.index, dfp[crisis_prob_col], lw=1.2, label=f"P(State={crisis_state} crisis)")
    ax2.axhline(0.5, color='gray', linestyle='--', alpha=0.5)
    ax2.set_ylim(0, 1)
    ax2.set_ylabel("Prob.")
    ax2.set_title(f"Posterior Crisis Probability (state = {crisis_state})")
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(loc="upper left")

    ax2.xaxis.set_major_locator(mdates.YearLocator(2))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig2.autofmt_xdate()

    plt.show()


def _logsumexp(a, axis=None):
    m = np.max(a, axis=axis, keepdims=True)
    out = m + np.log(np.sum(np.exp(a - m), axis=axis, keepdims=True))
    return np.squeeze(out, axis=axis)

def smoothed_posteriors(model, X):
    """
    Return gamma[t,k] = P(S_t=k | y_1:T) using forward–backward in log-space.
    Works with hmmlearn GaussianHMM.
    """
    # log likelihoods of emissions: shape (T, K)
    logB = model._compute_log_likelihood(X)
    log_pi = np.log(model.startprob_ + 1e-300)
    log_A  = np.log(model.transmat_  + 1e-300)
    T, K = logB.shape

    # Forward (log-alpha)
    log_alpha = np.zeros((T, K))
    log_alpha[0] = log_pi + logB[0]
    for t in range(1, T):
        # log_alpha[t,k] = logB[t,k] + logsum_i (log_alpha[t-1,i] + log_A[i,k])
        log_alpha[t] = logB[t] + _logsumexp(log_alpha[t-1][:, None] + log_A, axis=0)

    # Backward (log-beta)
    log_beta = np.zeros((T, K))
    for t in range(T-2, -1, -1):
        # log_beta[t,i] = logsum_j (log_A[i,j] + logB[t+1,j] + log_beta[t+1,j])
        log_beta[t] = _logsumexp(log_A + (logB[t+1] + log_beta[t+1])[None, :], axis=1)

    # Smoothed posteriors
    log_gamma = log_alpha + log_beta
    # normalize each t
    log_norm = _logsumexp(log_gamma, axis=1)
    gamma = np.exp(log_gamma - log_norm[:, None])
    return gamma  # shape (T, K)

def plot_crisis_probability(df_out, model, X, crisis_state=1, smooth_halflife=60, monthly_dots=True):
    # 1) smoothed posteriors
    gamma = smoothed_posteriors(model, X)
    prob = pd.Series(gamma[:, crisis_state], index=pd.to_datetime(df_out.index))

    # 2) optional denoising for visualization (presentation-only)
    prob_smooth = prob.ewm(halflife=smooth_halflife, min_periods=1).mean()
    prob_month  = prob.resample("M").mean() if monthly_dots else None

    # 3) plot: filled area + thin raw + bold smooth
    fig, ax = plt.subplots(figsize=(12, 2.8))
    ax.fill_between(prob.index, 0, prob, step='pre', alpha=0.15)
    ax.plot(prob.index, prob.values, lw=0.7, alpha=0.6, label="Smoothed posterior (daily)")
    ax.plot(prob_smooth.index, prob_smooth.values, lw=1.6, label=f"EWMA (half-life={smooth_halflife}d)")

    if monthly_dots:
        ax.plot(prob_month.index, prob_month.values, marker='o', ls='none', ms=3, alpha=0.8, label="Monthly mean")

    ax.axhline(0.5, color='gray', ls='--', lw=0.8, alpha=0.6)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Prob.")
    ax.set_title(f"Posterior Crisis Probability (state = {crisis_state})")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper left")

    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.autofmt_xdate()
    plt.show()

# ---- usage ----




if __name__ == "__main__":


    df = load_market_data(ticker="SPY", start="2000-01-01", end="2023-12-31", vol_window=20)
    dftrain = df[["Return", "Volume_z"]]
    print(df.head())

    mdl = GaussianHMM(n_components=2, covariance_type='full',
                            n_iter=100)

    mdl.fit(dftrain)



    print_hmm_params(mdl)

    X = dftrain.values

    # Posterior (smoothed) probabilities for each state
    probs = smoothed_posteriors(mdl, X)

    # Most likely state at each time step
    states = probs.argmax(axis=1)

    # Combine with your original dataframe
    df_out = df.copy()
    df_out["state"] = states
    df_out["p_state0"] = probs[:, 0]
    df_out["p_state1"] = probs[:, 1]


    plot_hmm_regimes(df_out, crisis_state=None)  # let the function infer the crisis label
    plot_crisis_probability(df_out, mdl, X, crisis_state=1)




# plot_hmm_regimes(df_out, crisis_state=1)   # force label 1 = crisis
# plot_hmm_regimes(df_out, crisis_state=None)  # let the function infer the crisis label