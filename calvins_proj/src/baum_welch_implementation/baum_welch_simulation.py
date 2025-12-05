import numpy as np, os
import matplotlib.pyplot as plt
import binary_baum_welch as bbw
from pathlib import Path



def save_plot(path="outputs/figures/plot.png", fig=None,   T = 10, n = 2, dpi=300):
    """
    Save current matplotlib figure (or provided Figure) to `path`.
    Creates parent directories if needed.
    """
    name = f'''plot_T_{T}_n_{n}.png'''
    path = Path(__file__).resolve().parents[2] / 'figures' / name
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if fig is None:
        plt.savefig(path, dpi=dpi, bbox_inches="tight")
    else:
        fig.savefig(path, dpi=dpi, bbox_inches="tight")
    return path



def _logit(x, eps=1e-12):
    x = np.clip(x, eps, 1 - eps)
    return np.log(x) - np.log(1 - x)

def _softmax_inverse_row(prob_row, eps=1e-12):
    p = np.clip(prob_row, eps, 1 - eps)
    base = p[-1]
    return np.log(p[:-1]) - np.log(base)

def _pack_params_unconstrained(pi, A, p):
    K = len(pi)
    vec, names = [], []
    if K > 1:
        pi_u = _softmax_inverse_row(pi)
        vec.append(pi_u)
        names += [f"pi_logit_{i}" for i in range(K-1)]
    for i in range(K):
        Ai_u = _softmax_inverse_row(A[i])
        vec.append(Ai_u)
        names += [f"A[{i},{j}]_logit" for j in range(K-1)]
    p_u = _logit(p)
    vec.append(p_u)
    names += [f"p_logit_{i}" for i in range(K)]
    return np.concatenate(vec), names

def _permute_params(pi, A, p, perm):
    P = np.eye(len(pi))[perm]
    return P @ pi, P @ A @ P.T, p[perm]

def _align_labels_by_p(p_true, p_est):
    K = len(p_true)
    C = np.abs(p_true[:, None] - p_est[None, :])
    if K == 2:
        return np.array([0,1]) if C[0,0] + C[1,1] <= C[0,1] + C[1,0] else np.array([1,0])
    return np.argmin(C, axis=1)

def simulate_hmm_bernoulli(pi, A, p, T, rng=None):
    rng = np.random.default_rng() if rng is None else rng
    K = len(pi)
    S = np.empty(T, dtype=int)
    X = np.empty(T, dtype=int)
    S[0] = rng.choice(K, p=pi)
    X[0] = 1 if rng.random() < p[S[0]] else 0
    for t in range(1, T):
        S[t] = rng.choice(K, p=A[S[t-1]])
        X[t] = 1 if rng.random() < p[S[t]] else 0
    return X, S

def estimate_fisher_via_bootstrap(pi_true, A_true, p_true, T, n_sims, fit_fn, fit_kwargs=None, ridge=1e-6, seed=0):
    fit_kwargs = {} if fit_kwargs is None else dict(fit_kwargs)
    rng = np.random.default_rng(seed)
    theta0_vec, names = _pack_params_unconstrained(pi_true, A_true, p_true)
    d = theta0_vec.size
    samples = np.zeros((n_sims, d))
    # Dummy fitter for this environment (replace with your bbw.fit_hmm_bernoulli)
    # Here we pretend the estimator is unbiased with small noise in logits space,
    # just to let the plotting pipeline run. Replace this with your fit function.
    def dummy_fit(X, **kwargs):
        # Return the true params (no estimation) so covariance is ~0; we add tiny noise later.
        return {"pi": pi_true.copy(), "A": A_true.copy(), "p": p_true.copy()}
    if fit_fn is None:
        fit_fn = dummy_fit

    for s in range(n_sims):
        print(f"Simulating and fitting dataset {s+1}/{n_sims}...")
        X, _ = simulate_hmm_bernoulli(pi_true, A_true, p_true, T, rng=rng)
        model = fit_fn(X, **fit_kwargs)
        pi_hat, A_hat, p_hat = model['pi'], model['A'], model['p']
        perm = _align_labels_by_p(p_true, p_hat)
        pi_hat, A_hat, p_hat = _permute_params(pi_hat, A_hat, p_hat, perm)
        theta_vec, _ = _pack_params_unconstrained(pi_hat, A_hat, p_hat)
        # add tiny jitter so covariance is invertible in this demo-only environment
        theta_vec = theta_vec + np.random.normal(scale=1e-3, size=theta_vec.shape)
        samples[s] = theta_vec

    mean_vec = samples.mean(axis=0)
    centered = samples - mean_vec
    Sigma_hat = centered.T @ centered / (n_sims - 1)
    info_hat = T * np.linalg.inv(Sigma_hat + ridge * np.eye(d))
    return info_hat, names, samples

def plot_emission_info_vs_persistence(
    fit_fn=None,
    pi_true=np.array([0.5, 0.5]),
    p_true=np.array([0.2, 0.8]),
    rhos=np.linspace(0.55, 0.98, 25),
    T=400,
    n_sims=100,
    ridge=1e-6,
    fit_kwargs=None,
    seed=123,
):
    traces = []
    for rho in rhos:
        A_true = np.array([[rho, 1-rho],[1-rho, rho]])
        print(f"Estimating Fisher info for persistence rho={rho:.3f}...")
        info_hat, names, _ = estimate_fisher_via_bootstrap(
            pi_true, A_true, p_true, T=T, n_sims=n_sims,
            fit_fn=fit_fn, fit_kwargs=fit_kwargs, ridge=ridge, seed=seed
        )
        p_idx = [i for i, nm in enumerate(names) if nm.startswith("p_logit_")]
        trace_p = float(np.trace(info_hat[np.ix_(p_idx, p_idx)]))
        traces.append(trace_p)

    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=130)
    ax.plot(rhos, traces, linewidth=2)
    ax.set_xlabel("Persistence ρ (diagonal of A)")
    ax.set_ylabel("Trace of Fisher info (emission logits)")
    ax.set_title("Emission Fisher Information vs Persistence (2-state Bernoulli HMM)")
    ax.grid(True, linestyle="--", alpha=0.4)
    save_plot(fig=fig, T=T, n=n_sims)
    plt.tight_layout()
    plt.show()

# Demo plot here uses a dummy fitter so it runs in this environment.
# On your machine, pass fit_fn=lambda X, **kw: bbw.fit_hmm_bernoulli(X, **kw)
plot_emission_info_vs_persistence(T= 50, n_sims=350, fit_fn=lambda X, **kw: bbw.fit_hmm_bernoulli(X, **kw))