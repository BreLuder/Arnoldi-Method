import numpy as np
import matplotlib.pyplot as plt

from hessenberg_matrix import hessenberg_matrix
from ritz_plot import plot_convergence, plot_ritz_comparison

n = 64
A = np.zeros((n, n))

for i in range(n):
    for j in range(n):
        if j == i or j == i + 1:
            A[i, j] = 1 / np.sqrt(j + 1)

H_square, H_final, ritz_history_1, ritz_history_2, ritz_history_3 = hessenberg_matrix(A, max_iter=20)

true_vals_A_complex, _ = np.linalg.eig(A)


final_ritz_complex, _ = np.linalg.eig(H_square)


idx_A = np.argsort(np.abs(true_vals_A_complex))[::-1]
true_eigenvalues_A = true_vals_A_complex[idx_A]

idx_H = np.argsort(np.abs(final_ritz_complex))[::-1]
final_ritz_values = final_ritz_complex[idx_H]

true_top3 = true_eigenvalues_A[:3]
ritz_top3 = final_ritz_values[:3]

plot_convergence(ritz_history_1, ritz_history_2, ritz_history_3, true_top3)
plot_ritz_comparison(true_eigenvalues_A, final_ritz_values)