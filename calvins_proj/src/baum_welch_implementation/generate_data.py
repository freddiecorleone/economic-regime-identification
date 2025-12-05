import pandas, numpy as np


def generate_markov_matrix(k=5):
    """
    Generates a k x k Markov transition matrix with random probabilities.
    Each row sums to 1.
    """
    matrix = np.array([np.random.dirichlet(np.ones(k)) for _ in range(k)])
    return matrix

def generate_bernoulli_probs(k):
    """
    Generates a 1 x k array of Bernoulli probabilities for each state.
    """
    return np.random.uniform(0, 1, size=k)

def generate_pi(k):
    p = np.random.dirichlet(np.ones(k))
    return p




def simulate_markov_chain(matrix, n=1000, initial_state=None):
    """
    Simulates a Markov chain of length n using the given transition matrix.
    Returns a list of visited states.
    """
    k = matrix.shape[0]
    states = []
    # Choose initial state randomly if not provided
    state = initial_state if initial_state is not None else np.random.choice(k)
    for _ in range(n):
        states.append(state)
        # Sample next state based on transition probabilities
        state = np.random.choice(k, p=matrix[state])
    return states




def generate_data(n=10, k = 2):
    matrix = generate_markov_matrix(k)
    bernoulli_ps = generate_bernoulli_probs(k)
    chain = simulate_markov_chain(matrix, n)
    bernoulli_outcomes = [np.random.binomial(1, bernoulli_ps[state]) for state in chain]
    return chain, bernoulli_outcomes, bernoulli_ps, matrix



chain, bernoulli_outcomes, bernoulli_ps, matrix = generate_data()




def hidden_markov_model(data, k):
    matrix = generate_markov_matrix(k)
    guess_bernoulli_ps = generate_bernoulli_probs(k)



def calculate_alphas(data, k):
    emission_likelihoods = []