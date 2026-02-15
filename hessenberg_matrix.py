import numpy as np

def hessenberg_matrix(matrix, max_iter):
  
  n = matrix.shape[0]
  v0 = np.random.rand(n, 1)
  initial_vector = v0 / (np.linalg.norm(v0)+1e-16)

  q_vectors = []
  q_1 = initial_vector
  q_vectors.append(q_1)

  tolerance = 1e-4

  lambda_1 = []
  lambda_2 = []
  lambda_3 = []

  m = 0
  H = np.zeros((max_iter+1, max_iter))


  for m in range(max_iter):
      r = matrix @ q_vectors[m]

      for j in range(m + 1):
          H[j, m] = np.dot(q_vectors[j].T, r).item()
          r = r - q_vectors[j] * H[j, m]

      H[m + 1, m] = np.linalg.norm(r)

      H_m = H[:m+1, :m+1]

      ritz_vals, _ = np.linalg.eig(H_m)

      idx = np.argsort(np.abs(ritz_vals))[::-1]
      sorted_ritz = ritz_vals[idx]

      lambda_1.append(sorted_ritz[0] if len(sorted_ritz) >= 1 else np.nan)
      lambda_2.append(sorted_ritz[1] if len(sorted_ritz) >= 2 else np.nan)
      lambda_3.append(sorted_ritz[2] if len(sorted_ritz) >= 3 else np.nan)
      if H[m + 1, m] < tolerance:
        break
      q_vectors.append(r / H[m + 1, m])
  H_final = H[:m +2, :m+1]
  H_square = H[:m+1,:m+1]
  return H_square, H_final, lambda_1, lambda_2, lambda_3
