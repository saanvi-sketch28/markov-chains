
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from numpy.linalg import eig
from IPython.display import display

# States: High demand (H), Low demand (L)
states = ['H', 'L']

# Transition matrix when Price is LOW (consumers likely to stay or move to High demand more)
P_low = np.array([[0.85, 0.15],
                  [0.40, 0.60]])  # rows: from H,L ; cols: to H,L

# Transition matrix when Price is HIGH (consumers more likely to move to Low demand)
P_high = np.array([[0.60, 0.40],
                   [0.20, 0.80]])

# Function to compute stationary distribution (left eigenvector of eigenvalue 1)
def stationary_distribution(P):
    vals, vecs = eig(P.T)
    # find index of eigenvalue 1 (or closest to 1)
    idx = np.argmin(np.abs(vals - 1))
    stat = np.real(vecs[:, idx])
    stat = stat / stat.sum()
    return stat

stat_low = stationary_distribution(P_low)
stat_high = stationary_distribution(P_high)

# Display transition matrices and stationary distributions in dataframes
df_P_low = pd.DataFrame(P_low, index=['from H','from L'], columns=['to H','to L'])
df_P_high = pd.DataFrame(P_high, index=['from H','from L'], columns=['to H','to L'])
df_stats = pd.DataFrame({
    'State': states*2,
    'Stationary': np.concatenate([stat_low, stat_high]),
    'Regime': ['Low price']*2 + ['High price']*2
})

print("Transition matrix - Low price")
display(df_P_low)
print("Transition matrix - High price")
display(df_P_low)
print("Stationary distributions by price regime")
display(df_P_low)

# Simulate a non-homogeneous Markov chain: alternate price regime every 50 steps
np.random.seed(42)
T = 500
regime_period = 50
states_idx = {0:'H', 1:'L'}
# Start in H (0)
current = 0
path = np.zeros(T, dtype=int)
path[0] = current

for t in range(1, T):
    regime = 'low' if (t // regime_period) % 2 == 0 else 'high'
    P = P_low if regime == 'low' else P_high
    current = np.random.choice([0,1], p=P[current])
    path[t] = current

# compute running proportion in H
running_prop_H = [np.mean(path[:t+1]==0) for t in range(T)]

# Plot running proportion of High demand over time
plt.figure(figsize=(8,4))
plt.plot(range(T), running_prop_H)
plt.xlabel('Time step')
plt.ylabel('Proportion of time in High demand (H)')
plt.title('Running proportion in H for a non-homogeneous chain (price regime alternates every 50 steps)')
plt.grid(True)
plt.tight_layout()
plt.show()

# Also print the stationary distributions for reference
print("Stationary distribution under Low price regime:  P(H) = {:.3f}, P(L) = {:.3f}".format(stat_low[0], stat_low[1]))
print("Stationary distribution under High price regime: P(H) = {:.3f}, P(L) = {:.3f}".format(stat_high[0], stat_high[1]))
