import numpy as np

# ---------- K-means-ish init for Bernoulli X in {0,1} ----------
def kmeans_init_bernoulli(X, K=2, window=10, persistence=0.9, random_state=0):
    """
    Build a continuous proxy feature from the binary series (rolling mean),
    run 1D k-means to get labels, then initialize p, pi, A.
    """
    rng = np.random.default_rng(random_state)
    T = len(X)
    # rolling mean (length T - window + 1); align to end of each window
    roll = np.convolve(X, np.ones(window)/window, mode='valid')

    # 1D k-means with K clusters; init centers as quantiles
    centers = np.quantile(roll, np.linspace(0.2, 0.8, K))
    for _ in range(50):
        d = np.abs(roll[:, None] - centers[None, :])
        labels_roll = d.argmin(axis=1)
        new_centers = np.array([
            roll[labels_roll == k].mean() if np.any(labels_roll == k) else centers[k]
            for k in range(K)
        ])
        if np.allclose(new_centers, centers, atol=1e-6):
            break
        centers = new_centers

    # expand labels to full length (pad the first window-1)
    labels = np.zeros(T, dtype=int)
    labels[:window-1] = labels_roll[0]
    labels[window-1:] = labels_roll

    # emission params p_k
    p = np.zeros(K)
    for k in range(K):
        idx = np.where(labels == k)[0]
        p[k] = X[idx].mean() if len(idx) > 0 else X.mean()
    p = np.clip(p, 1e-6, 1 - 1e-6)

    # initial distribution pi
    counts = np.bincount(labels, minlength=K).astype(float)
    pi = counts / counts.sum()

    # transition matrix A with smoothing + persistence prior
    A = np.ones((K, K)) * 1e-6
    for t in range(T-1):
        A[labels[t], labels[t+1]] += 1.0
    A = A / A.sum(axis=1, keepdims=True)

    # blend with a persistence prior to avoid brittle rows
    prior = np.eye(K) * persistence + (1 - persistence) / (K - 1) * (1 - np.eye(K))
    A = 0.5 * A + 0.5 * prior
    return {"p": p, "pi": pi, "A": A, "labels": labels}

# ---------- Scaled forward-backward for Bernoulli emissions ----------
def forward_backward_bernoulli(X, pi, A, p):
    """
    X: (T,) in {0,1}; pi: (K,), A: (K,K), p: (K,) success probs
    Returns: alpha, beta, gamma, xi, loglik
    """
    T = len(X); K = len(pi)
    # emission likelihoods B[t,k] = P(X_t | state k)
    B = np.empty((T, K))
    for k in range(K):
        B[:, k] = p[k]**X * (1 - p[k])**(1 - X)
    B = np.clip(B, 1e-300, None)

    # forward with scaling
    alpha = np.zeros((T, K))
    c = np.zeros(T)
    alpha[0] = pi * B[0]
    c[0] = alpha[0].sum() + 1e-300
    alpha[0] /= c[0]
    for t in range(1, T):
        alpha[t] = (alpha[t-1] @ A) * B[t]
        c[t] = alpha[t].sum() + 1e-300
        alpha[t] /= c[t]

    # backward with *consistent* scaling: divide by c[t+1]
    beta = np.zeros((T, K))
    beta[-1] = 1.0
    for t in range(T-2, -1, -1):
        beta[t] = (A * B[t+1]).dot(beta[t+1])
        beta[t] /= (beta[t].sum() + 1e-300)  # stable; equivalent to dividing by c[t+1] up to a constant

    # posteriors
    gamma = alpha * beta
    gamma /= gamma.sum(axis=1, keepdims=True)

    # two-slice posteriors
    xi = np.zeros((T-1, K, K))
    for t in range(T-1):
        un = (alpha[t][:, None] * A) * (B[t+1] * beta[t+1])[None, :]
        xi[t] = un / (un.sum() + 1e-300)

    loglik = np.sum(np.log(c))
    return alpha, beta, gamma, xi, loglik

# ---------- One EM step (M-step) ----------
def mstep_bernoulli(X, gamma, xi):
    K = gamma.shape[1]
    # initial distribution
    pi = gamma[0] / gamma[0].sum()
    # transitions
    A = xi.sum(axis=0)
    A = A / A.sum(axis=1, keepdims=True)
    # emissions (Bernoulli)
    weights = gamma.sum(axis=0) + 1e-12
    p = (gamma * X[:, None]).sum(axis=0) / weights
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return pi, A, p

# ---------- Baum–Welch loop with k-means init and restarts ----------
def fit_hmm_bernoulli(
    X, K=2, max_iter=200, tol=1e-6, n_restarts=5,
    init_mode="kmeans", window=10, persistence=0.9, seed=0
):
    rng = np.random.default_rng(seed)
    best = None
    for r in range(n_restarts):
        # init
        if init_mode == "kmeans":
            ini = kmeans_init_bernoulli(X, K=K, window=window, persistence=persistence,
                                        random_state=int(rng.integers(0, 1e9)))
            pi, A, p = ini["pi"], ini["A"], ini["p"]
        else:
            pi = np.ones(K) / K
            A = rng.uniform(0, 1, (K, K)); A /= A.sum(axis=1, keepdims=True)
            p = rng.uniform(0.1, 0.9, K)

        last_ll = -np.inf
        for it in range(max_iter):
            alpha, beta, gamma, xi, ll = forward_backward_bernoulli(X, pi, A, p)
            pi, A, p = mstep_bernoulli(X, gamma, xi)
            if abs(ll - last_ll) < tol:
                break
            last_ll = ll

        if (best is None) or (ll > best["ll"]):
            best = {"pi": pi, "A": A, "p": p, "ll": ll, "iters": it+1}

    # optional: order states by p (so state 0 has smaller success prob)
    order = np.argsort(best["p"])
    Pperm = np.eye(K)[order]
    best["p"] = best["p"][order]
    best["pi"] = (Pperm @ best["pi"])
    best["A"]  = Pperm @ best["A"] @ Pperm.T
    return best

# ---------- Viterbi (hard path) ----------
def viterbi_bernoulli(X, pi, A, p):
    T, K = len(X), len(pi)
    logA = np.log(A + 1e-300)
    logpi = np.log(pi + 1e-300)
    logB = np.vstack([X * np.log(p + 1e-300) + (1 - X) * np.log(1 - p + 1e-300)
                      for _ in range(T)])

    delta = np.zeros((T, K))
    psi = np.zeros((T, K), dtype=int)
    delta[0] = logpi + logB[0]
    for t in range(1, T):
        for k in range(K):
            vals = delta[t-1] + logA[:, k]
            psi[t, k] = np.argmax(vals)
            delta[t, k] = np.max(vals) + logB[t, k]
    path = np.zeros(T, dtype=int)
    path[-1] = np.argmax(delta[-1])
    for t in range(T-2, -1, -1):
        path[t] = psi[t+1, path[t+1]]
    return path


rng = np.random.default_rng(123)
T = 200
pi_true = np.array([0.9, 0.1])
A_true  = np.array([[0.91, 0.09],
                    [0.12, 0.88]])
p_true  = np.array([0.15, 0.85])

S = np.zeros(T, dtype=int)
S[0] = rng.choice([0,1], p=pi_true)
X = np.zeros(T, dtype=int)
X[0] = rng.random() < p_true[S[0]]
for t in range(1, T):
    S[t] = rng.choice([0,1], p=A_true[S[t-1]])
    X[t] = rng.random() < p_true[S[t]]

# Fit with k-means init + EM restarts
model = fit_hmm_bernoulli(X, K=2, n_restarts=10, init_mode="kmeans",
                          window=10, persistence=0.9, seed=7)
print("pi_est:", np.round(model["pi"], 3))
print("A_est:\n", np.round(model["A"], 3))
print("p_est:", np.round(model["p"], 3))

# Decode hard path (optional)
#path = viterbi_bernoulli(X, model["pi"], model["A"], model["p"])
