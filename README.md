A Python-based implementation of the Arnoldi Iteration designed to approximate the eigenvalues of large matrices using Krylov subspaces.
This project transforms a standard matrix into an upper Hessenberg matrix and tracks the convergence of Ritz Values toward the true eigenvalues of the system.

Features:

Hessenberg Decomposition: Efficiently constructs the orthonormal basis and the Hessenber matrix using the Modified Gram-Schmidt process.

Real-Time Convergence Tracking: Captures the "history" of the top 3 Ritz values to visualize how the algorithm "learns" the matrix spectrum.

Error Handling: Includes safeguards for invariant subspaces (zero-norm candidates) and dynamic matrix sizing.

Visual Analytics: Side-by-side comparison of True vs. Approximate spectra.Convergence plots showing Ritz values locking onto targets.