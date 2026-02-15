import matplotlib.pyplot as plt
import numpy as np

def plot_convergence(ritz_history_1, ritz_history_2, ritz_history_3, true_top3):

  plt.figure(figsize=(8, 4))

  plt.plot(np.abs(ritz_history_1), label='Largest Ritz Value (θ1)', color='r', linewidth=2)
  plt.plot(np.abs(ritz_history_2), label='2nd Largest Ritz Value (θ2)', color='g', linewidth=2)
  plt.plot(np.abs(ritz_history_3), label='3rd Largest Ritz Value (θ3)', color='b', linewidth=2)

  plt.axhline(np.abs(true_top3[0]), color='darkred', linestyle='--', alpha=0.6, label=f'Target λ1 = {true_top3[0]:.2f}')
  plt.axhline(np.abs(true_top3[1]), color='darkgreen', linestyle='--', alpha=0.6, label=f'Target λ2 = {true_top3[1]:.2f}')
  plt.axhline(np.abs(true_top3[2]), color='darkblue', linestyle='--', alpha=0.6, label=f'Target λ3 = {true_top3[2]:.2f}')

  plt.xlabel('Iteration (m)')
  plt.ylabel('Magnitude (Absolute Value)')
  plt.title('Convergence of Ritz Values toward True Eigenvalues')
  plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left') # Moves legend outside to avoid overlap
  plt.grid(True, which='both', linestyle='--', alpha=0.5)
  plt.tight_layout()
  plt.show()


def plot_ritz_comparison(true_eigenvalues_A, final_ritz_values):
  fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 4))

  magnitudes_A = np.abs(true_eigenvalues_A)
  ax1.bar(range(len(magnitudes_A)), magnitudes_A, color='skyblue', edgecolor='navy')
  ax1.set_title('Full Spectrum: Eigenvalues of Original Matrix')
  ax1.set_xlabel('Index (Sorted by Magnitude)')
  ax1.set_ylabel('Magnitude')
  ax1.grid(axis='y', linestyle='--', alpha=0.6)
  
  magnitudes_H = np.abs(final_ritz_values)
  ax2.bar(range(len(magnitudes_H)), magnitudes_H, color='salmon', edgecolor='darkred')
  ax2.set_title(f'Krylov Approximation: Ritz Values of Hessember Matrix')
  ax2.set_xlabel('Index (Sorted by Magnitude)')
  ax2.set_ylabel('Magnitude') 
  ax2.grid(axis='y', linestyle='--', alpha=0.6)
  
  max_val = max(np.max(magnitudes_A), np.max(magnitudes_H))
  ax1.set_ylim(0, max_val * 1.1)
  ax2.set_ylim(0, max_val * 1.1)
  
  plt.tight_layout()
  plt.show()