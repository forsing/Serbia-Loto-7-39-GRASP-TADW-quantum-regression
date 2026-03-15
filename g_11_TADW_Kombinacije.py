# https://graphsinspace.net
# https://tigraphs.pmf.uns.ac.rs

# TADW - text-associated (kod nas nema tekst, može se koristiti samo struktura)

# GRASP + kvantna regresija, deterministički, strukturno
# Varijanta: TADW – struktura kao "tekst", faktorizacija M ≈ W H T^T

"""
TADW (Text-associated Deep Walk): bez teksta, T = strukturni atributi (A+I).
M = PPMI / random-walk matrica; faktorizacija M ≈ W H T^T daje W = embedding.
"""


"""
TADW (Text-associated Deep Walk). 
Pošto nema teksta, koristi se samo struktura:

M (DeepWalk-style): P = normalizovana A po vrstama; 
S = prosek od P + P² + … + P^TADW_POWER; 
PPMI od S (zajednička verovatnoća, log, max(0,·)) (39×39).

T („tekst“ = atributi): 
T = A + I (redovi = strukturni vektor po čvoru) (39×39).

Faktorizacija: 
M ≈ W H Tᵀ → B = M T (TᵀT + reg I)⁻¹; 
SVD(B) = U Σ Vᵀ; 
embedding W = prvih k kolona od U√Σ (39×k).

Normalizacija u [0, π].
"""


import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)

import numpy as np
import pandas as pd

from itertools import combinations

from qiskit_machine_learning.utils import algorithm_globals
from qiskit.circuit.library import ZZFeatureMap, TwoLocal
from qiskit.quantum_info import Statevector, Pauli

CSV_PATH = "/data/loto7hh_4580_k21.csv"

df = pd.read_csv(CSV_PATH)
print()
print(df)
print()
"""
      Num1  Num2  Num3  Num4  Num5  Num6  Num7
0        5    14    15    17    28    30    34
1        2     3    13    18    19    23    37
2       13    17    18    20    21    26    39
3       17    20    23    26    35    36    38
4        3     4     8    11    29    32    37
...    ...   ...   ...   ...   ...   ...   ...
4575     2     5    12    14    23    24    32
4576     5     6    12    18    22    29    31
4577     1     9    10    16    22    24    31
4578    13    16    24    28    33    34    35
4579     9    10    27    29    30    34    37

[4580 rows x 7 columns]
"""


SEED = 39
np.random.seed(SEED)
algorithm_globals.random_seed = SEED

EMBED_DIM = 3    # dimenzija embeddinga
MAX_EPOCHS = 20  # dovoljan broj iteracija
LR = 0.2         # learning rate (step size)
FD_EPS = 1e-3    # finite difference epsilon (za numeričku derivaciju)

TADW_POWER = 10  # number of iterations
TADW_REG = 1e-6  # regularization parameter


def load_draws(csv_path=CSV_PATH):
    df = pd.read_csv(csv_path, encoding="utf-8")
    expected_cols = [f"Num{i}" for i in range(1, 8)]
    for c in expected_cols:
        if c not in df.columns:
            raise ValueError(f"Nedostaje kolona {c} u CSV fajlu.")
    draws = []
    for _, row in df.iterrows():
        nums = [int(row[f"Num{i}"]) for i in range(1, 8)]
        nums_sorted = sorted(nums)
        draws.append(nums_sorted)
    return draws


def compute_cooccurrence_matrix(draws):
    M = np.zeros((40, 40), dtype=np.int64)
    for draw in draws:
        for i_idx in range(len(draw)):
            for j_idx in range(i_idx + 1, len(draw)):
                a = draw[i_idx]
                b = draw[j_idx]
                M[a, b] += 1
                M[b, a] += 1
    return M


def compute_tadw_embeddings(M, k=EMBED_DIM):
    A = M[1:40, 1:40].astype(float)
    row_sum = A.sum(axis=1, keepdims=True)
    row_sum[row_sum == 0] = 1.0
    P = A / row_sum
    S = np.zeros_like(P)
    Pk = np.eye(39)
    for t in range(1, TADW_POWER + 1):
        Pk = Pk @ P
        S += Pk
    S /= TADW_POWER
    tot = S.sum()
    if tot < 1e-12:
        tot = 1.0
    P_mat = S / tot
    P_row = P_mat.sum(axis=1, keepdims=True)
    P_col = P_mat.sum(axis=0, keepdims=True)
    ppmi = np.log2((P_mat + 1e-12) / (P_row * P_col + 1e-12) + 1e-12)
    M_mat = np.maximum(ppmi, 0.0)
    T = A + np.eye(39)
    TtT = T.T @ T + TADW_REG * np.eye(39)
    B = M_mat @ T @ np.linalg.inv(TtT)
    U, S_svd, _ = np.linalg.svd(B, full_matrices=False)
    n_comp = min(k, len(S_svd))
    emb = U[:, :n_comp] * np.sqrt(np.maximum(S_svd[:n_comp], 1e-12))
    if n_comp < k:
        emb = np.hstack([emb, np.tile(emb[:, -1:], (1, k - n_comp))])
    for d in range(k):
        col = emb[:, d]
        min_v, max_v = col.min(), col.max()
        if max_v - min_v > 0:
            emb[:, d] = (col - min_v) / (max_v - min_v) * np.pi
        else:
            emb[:, d] = 0.0
    return emb


def structural_target_from_graph(M):
    degrees = M.sum(axis=1)
    deg_sub = degrees[1:40].astype(float)
    min_v = deg_sub.min()
    max_v = deg_sub.max()
    if max_v - min_v > 0:
        deg_sub = (deg_sub - min_v) / (max_v - min_v)
    else:
        deg_sub = np.zeros_like(deg_sub)
    return deg_sub


class QuantumRegressor:
    def __init__(self, num_features: int):
        self.num_features = num_features
        self.feature_map = ZZFeatureMap(feature_dimension=num_features, reps=1)
        self.ansatz = TwoLocal(
            num_qubits=num_features,
            rotation_blocks="ry",
            entanglement_blocks="cz",
            reps=1,
            insert_barriers=False,
        )
        self.observable = Pauli("Z" * num_features)
        self.num_params = len(self.ansatz.parameters)
        self.theta = np.zeros(self.num_params, dtype=float)
        self.base_circuit = self.feature_map.compose(self.ansatz)

    def _predict_single(self, x_vec, theta_vec):
        param_bind = {}
        for p, val in zip(self.feature_map.parameters, x_vec):
            param_bind[p] = float(val)
        for p, val in zip(self.ansatz.parameters, theta_vec):
            param_bind[p] = float(val)
        bound = self.base_circuit.assign_parameters(param_bind, inplace=False)
        sv = Statevector.from_instruction(bound)
        exp = np.real(sv.expectation_value(self.observable))
        n = self.num_features
        norm_exp = (exp + n) / (2.0 * n)
        return float(norm_exp)

    def predict(self, X):
        preds = [self._predict_single(x, self.theta) for x in X]
        return np.array(preds, dtype=float)

    def _loss(self, theta_vec, X, y):
        preds = [self._predict_single(x, theta_vec) for x in X]
        preds = np.array(preds, dtype=float)
        diff = preds - y
        return float(np.mean(diff * diff))

    def fit(self, X, y, epochs=MAX_EPOCHS, lr=LR, fd_eps=FD_EPS):
        theta = self.theta.copy()
        for _ in range(epochs):
            grad = np.zeros_like(theta)
            for j in range(len(theta)):
                orig = theta[j]
                theta[j] = orig + fd_eps
                loss_plus = self._loss(theta, X, y)
                theta[j] = orig - fd_eps
                loss_minus = self._loss(theta, X, y)
                theta[j] = orig
                grad[j] = (loss_plus - loss_minus) / (2.0 * fd_eps)
            theta = theta - lr * grad
        self.theta = theta


def greedy_best_combo(pred_scores, M):
    order = sorted(range(1, 40), key=lambda i: pred_scores[i], reverse=True)
    chosen = [order[0]]
    while len(chosen) < 7:
        best_candidate = None
        best_value = None
        for cand in order:
            if cand in chosen:
                continue
            value = pred_scores[cand]
            for c in chosen:
                value += M[cand, c]
            if best_value is None or value > best_value:
                best_value = value
                best_candidate = cand
        chosen.append(best_candidate)
    chosen.sort()
    return tuple(chosen)


def main():
    draws = load_draws()
    M = compute_cooccurrence_matrix(draws)
    emb = compute_tadw_embeddings(M, k=EMBED_DIM)

    x_train = emb
    y_train = structural_target_from_graph(M)

    qreg = QuantumRegressor(num_features=EMBED_DIM)
    qreg.fit(x_train, y_train)

    y_pred = qreg.predict(x_train)
    pred_scores = {i: float(y_pred[i - 1]) for i in range(1, 40)}
    best_combo = greedy_best_combo(pred_scores, M)

    print()
    print("Predikcija (TADW + kvantna regresija, deterministički, strukturno):")
    print(best_combo)
    print()
    print("Score:", pred_scores[best_combo[0]])
    print()
    """
    Predikcija (TADW + kvantna regresija, deterministički, strukturno):
    (8, 11, x, y, z, 33, 34)

    Score: 0.5006446136831523
    """


if __name__ == "__main__":
    main()

