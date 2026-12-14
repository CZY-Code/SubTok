# Implement multi-head clustering of third-order token tensors, using the multi-view subspace clustering method
#
# Multi-View Subspace Clustering (MVSC)
# ------------------------------------------------------------------
# The core is the self-representation model: samples in the same subspace can be represented by the same subspace
# Other samples within are linearly reconstructed, that is
#
#       X_v ≈ Z_v X_v ,      v = 1 .. H
#
# where X_v ∈ R^{N×D} is the data of the v-th view (N samples, each sample has D-dimensional features),
# Z_v ∈ R^{N×N} is the self-representation coefficient matrix of the view, Z_v[i, j] reflects the reconstructed sample i of sample j
# contribution, thus naturally encoding the subspace belonging relationship between samples.
#
# After each view learns {Z_v}, use them to construct a consensus affinity matrix
#
#       A = 1/H · Σ_v (|Z_v| + |Z_v|^T) / 2 ,
#
# Then perform spectral clustering on A to obtain the final cluster division. The difference between different MVSC methods mainly lies in the control of Z_v
# Regularization term selection (Frobenius / L1 sparse / low rank / tensor core norm, etc.), this document implements two optimal
# Commonly used, completely differentiable, pure torch solver:
#
#   1. LSR (Least Squares Regression) - Frobenius regular, closed form solution, fastest;
#   2. Sparse (ADMM) - L1 regular + diag(Z)=0 constraint, cleaner
#                                          Block diagonal structure.
#
# refer to:
#   - Zhu et al., "Multi-view Deep Subspace Clustering Networks", arXiv:1908.01978
#   - Lu et al., "Robust and Efficient Subspace Segmentation via LSR" (ECCV'12)
#   - Elhamifar & Vidal, "Sparse Subspace Clustering" (SSC)

import torch

# --------------------------------------------------------------------------- #
# 1. Solve the self-represented coefficient matrix #
# --------------------------------------------------------------------------- #
def self_representation_lsr(X: torch.Tensor, lam: float = 1e-2) -> torch.Tensor:
    """Least squares regression (LSR) self-represented, closed-form solution.

    Solve for each view

        min_Z ||X - Z X||_F^2 + lam ||Z||_F^2

    Derivating Z and setting it to zero gives

        Z (X X^T + lam I) = X X^T => Z = (X X^T)(X X^T + lam I)^{-1}

    Because X X^T is symmetric, ultimately Z is also densely symmetric. The whole process only involves matmul and
    Solving systems of linear equations, end-to-end differentiable.

    Args:
        X: multi-view tensor, shape ``[H, N, D]`` (H views, N samples, D features).
             Single view ``[N, D]`` is also supported.
        lam: Frobenius regular strength λ > 0, the larger Z, the smoother it will be.

    Returns:
        Self-representing coefficient tensor of shape ``[H, N, N]`` (or single view ``[N, N]``)."""
    squeeze = X.dim() == 2
    if squeeze:
        X = X.unsqueeze(0)                                   # [1, N, D]

    H, N, _ = X.shape
    # G = X X^T, shape [H, N, N], is the Gram (inner product) matrix between samples.
    G = X @ X.transpose(-1, -2)                              # [H, N, N]
    I = torch.eye(N, device=X.device, dtype=X.dtype).expand(H, N, N)

    # Solve for Z (G + λI) = G <=> (G + λI) Z^T = G^T = G (G is symmetric).
    # Using solve instead of explicit inversion is more numerically stable.
    Zt = torch.linalg.solve(G + lam * I, G)                  # [H, N, N] = Z^T
    Z = Zt.transpose(-1, -2)

    return Z.squeeze(0) if squeeze else Z


def self_representation_sparse(
    X: torch.Tensor,
    lam: float = 5e-2,
    rho: float = 1.0,
    num_iters: int = 100,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Sparse self-representation (SSC-like), solved iteratively with ADMM.

    Solve for each view

        min_{Z} ||X - Z X||_F^2 + lam ||Z||_1 , s.t. diag(Z) = 0

    Introduce the auxiliary variable C to split L1 and the quadratic term to obtain the standard ADMM:

        Z <- (X X^T + rho I)^{-1} (X X^T + rho (C - U))
        C <- soft_threshold(Z + U, lam / rho) , then set the opposite angle to 0
        U <- U + Z - C

    where soft_threshold is the element-wise soft threshold operator. The constraint diag(Z)=0 is used to exclude samples
    Trivial solutions to self-reconstruction. Compared to LSR, the diagonal structure of the affinity matrix blocks of the sparse solution is clearer.

    Args:
        X: ``[H, N, D]`` or ``[N, D]``.
        lam: L1 regular intensity.
        rho: ADMM penalty parameter.
        num_iters: number of ADMM iteration steps.
        eps: Numerical stability term.

    Returns:
        Self-representing coefficient tensor ``[H, N, N]`` (or ``[N, N]``)."""
    squeeze = X.dim() == 2
    if squeeze:
        X = X.unsqueeze(0)

    H, N, _ = X.shape
    G = X @ X.transpose(-1, -2)                              # [H, N, N]
    I = torch.eye(N, device=X.device, dtype=X.dtype).expand(H, N, N)

    # Pre-decomposed (G + rho I), multiplexed at each step.
    A = G + rho * I
    A_inv = torch.linalg.inv(A)                              # [H, N, N]

    Z = torch.zeros_like(G)
    C = torch.zeros_like(G)
    U = torch.zeros_like(G)
    thresh = lam / rho

    diag_idx = torch.arange(N, device=X.device)
    for _ in range(num_iters):
        # Z update: closed least squares.
        Z = A_inv @ (G + rho * (C - U))
        # C update: soft threshold + dediagonal.
        V = Z + U
        C = torch.sign(V) * torch.clamp(V.abs() - thresh, min=0.0)
        C[..., diag_idx, diag_idx] = 0.0
        # Dual variable update.
        U = U + Z - C

    Z = C  # Use C that satisfies the constraints as the final coefficients.
    return Z.squeeze(0) if squeeze else Z


# --------------------------------------------------------------------------- #
# 2. Consensus affinity matrix #
# --------------------------------------------------------------------------- #
def build_affinity(Z: torch.Tensor, normalize: bool = True) -> torch.Tensor:
    """Construction of consensus affinity matrix from multi-view self-representation coefficients.

        A = 1/H · Σ_v (|Z_v| + |Z_v|^T) / 2

    Symmetry ensures that A is a legal undirected graph weight; cross-view averaging is multi-view information fusion.

    Args:
        Z: ``[H, N, N]`` or ``[N, N]``.
        normalize: Whether to normalize |Z_v| of each view by the maximum value of the row to avoid a certain view
                   Because the numerical scale is too large, it dominates the fusion results.

    Returns:
        Consensus affinity matrix ``[N, N]``, symmetric, non-negative."""
    if Z.dim() == 2:
        Z = Z.unsqueeze(0)

    absZ = Z.abs()
    if normalize:
        # Normalize row by row to stabilize the scale between different views.
        row_max = absZ.amax(dim=-1, keepdim=True).clamp_min(1e-12)
        absZ = absZ / row_max

    sym = (absZ + absZ.transpose(-1, -2)) * 0.5              # [H, N, N]
    A = sym.mean(dim=0)                                      # [N, N]
    return A


# --------------------------------------------------------------------------- #
# 3. Spectral clustering #
# --------------------------------------------------------------------------- #
def spectral_clustering(
    A: torch.Tensor,
    n_clusters: int,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Perform normalized spectral clustering (Ng-Jordan-Weiss) on the affinity matrix A.

    Steps:
        1. Degree matrix D = diag(A·1), symmetric normalization L_sym = I - D^{-1/2} A D^{-1/2};
        2. Take the k smallest eigenvectors of L_sym to form the spectral embedding U ∈ R^{N×k};
        3. Use KMeans to obtain cluster labels after row-by-row L2 normalization of U.

    Use ``torch.linalg.eigh`` (symmetric eigendecomposition) to ensure numerical stability.

    Args:
        A: Consensus affinity matrix ``[N, N]``, symmetric and non-negative.
        n_clusters: target number of clusters k.
        eps: Numerical stability term.

    Returns:
        Cluster label ``LongTensor``, shape ``[N]``."""
    N = A.shape[0]
    A = 0.5 * (A + A.T)                                      # forced symmetry

    # Symmetric normalized Laplacian: L_sym = I - D^{-1/2} A D^{-1/2}.
    d = A.sum(dim=1)
    d_inv_sqrt = torch.rsqrt(d.clamp_min(eps))
    L = torch.eye(N, device=A.device, dtype=A.dtype) -\
        (d_inv_sqrt.unsqueeze(1) * A * d_inv_sqrt.unsqueeze(0))
    L = 0.5 * (L + L.T)

    # The smallest k eigenvectors (eigh returns ascending eigenvalues).
    eigvals, eigvecs = torch.linalg.eigh(L)                  # Ascending order
    U = eigvecs[:, :n_clusters]                              # [N, k]

    # Line-by-line normalization (a key step in the NJW paper).
    U = U / U.norm(dim=1, keepdim=True).clamp_min(eps)

    labels = _kmeans(U, n_clusters)
    return labels


def _kmeans(feats: torch.Tensor, n_clusters: int) -> torch.Tensor:
    """Do KMeans on spectral embedding; use fast_pytorch_kmeans first, otherwise fall back to pure torch implementation."""
    feats32 = feats.float()
    try:
        from fast_pytorch_kmeans import KMeans
        km = KMeans(n_clusters=n_clusters, mode="euclidean", verbose=0)
        return km.fit_predict(feats32).to(torch.long)
    except Exception:
        return _kmeans_torch(feats32, n_clusters)


def _kmeans_torch(
    feats: torch.Tensor,
    n_clusters: int,
    num_iters: int = 50,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Minimalist Lloyd's KMeans (pure torch) as a dependency-free fallback solution."""
    N = feats.shape[0]
    # Use the first k (shuffled) points as the initial center.
    perm = torch.randperm(N, device=feats.device)[:n_clusters]
    centers = feats[perm].clone()
    labels = torch.zeros(N, dtype=torch.long, device=feats.device)

    for _ in range(num_iters):
        dist = torch.cdist(feats, centers)                  # [N, k]
        new_labels = dist.argmin(dim=1)
        if torch.equal(new_labels, labels):
            break
        labels = new_labels
        for c in range(n_clusters):
            mask = labels == c
            if mask.any():
                centers[c] = feats[mask].mean(dim=0)
    return labels


# --------------------------------------------------------------------------- #
# 4. Main entrance #
# --------------------------------------------------------------------------- #
def multi_view_subspace_clustering(
    X: torch.Tensor,
    n_clusters: int,
    method: str = "lsr",
    lam: float | None = None,
    return_extras: bool = False,
    **solver_kwargs,
):
    """Main entrance to multi-view subspace clustering.

    Args:
        X: multi-view token tensor, shape ``[H, N, D]``
                    (H number of views/heads, N number of samples, D feature length).
        n_clusters: target number of clusters k.
        method: Self-representing solver, ``"lsr"`` (closed form, fast) or ``"sparse"`` (ADMM).
        lam: Regular strength; when None, the default value is taken according to the method.
        return_extras: Whether to return (Z, affinity) additionally to facilitate debugging/visualization.
        **solver_kwargs: Transmitted to solvers (such as sparse's rho / num_iters).

    Returns:
        labels: cluster label ``LongTensor`` ``[N]``.
        If ``return_extras=True``, return ``(labels, Z, A)``, where
        ``Z`` is a ``[H, N, N]`` self-represented tensor, and ``A`` is a ``[N, N]`` consensus affinity matrix."""
    if X.dim() != 3:
        raise ValueError(f"期望输入形状 [H, N, D]，实际得到 {tuple(X.shape)}")

    if method == "lsr":
        Z = self_representation_lsr(X, lam=1e-2 if lam is None else lam,
                                    **solver_kwargs)
    elif method == "sparse":
        Z = self_representation_sparse(X, lam=5e-2 if lam is None else lam,
                                       **solver_kwargs)
    else:
        raise ValueError(f"未知 method={method!r}，应为 'lsr' 或 'sparse'")

    A = build_affinity(Z)
    labels = spectral_clustering(A, n_clusters)

    if return_extras:
        return labels, Z, A
    return labels


if __name__ == "__main__":
    # Simple self-test: Construct 3 views and 3 clearly separated clusters to verify whether it can be restored.
    torch.manual_seed(0)
    H, D = 4, 16
    k = 3
    per = 20
    N = k * per

    # One basis vector per cluster, sample = basis + small noise; use different random projections for each view.
    labels_gt = torch.arange(k).repeat_interleave(per)
    bases = torch.randn(k, D)
    views = []
    for _ in range(H):
        P = torch.randn(D, D)
        base_v = bases @ P
        Xv = base_v[labels_gt] + 0.05 * torch.randn(N, D)
        views.append(Xv)
    X = torch.stack(views, dim=0)                            # [H, N, D]

    # Note: KMeans uses fast_pytorch_kmeans in the final step, and its internal initialization is random.
    # (manual_seed is ignored), so the accuracy on toy data will fluctuate slightly between multiple runs.
    for m in ("lsr", "sparse"):
        pred = multi_view_subspace_clustering(X, n_clusters=k, method=m)
        # Estimating clustering accuracy using mode matching.
        acc = 0.0
        for c in range(k):
            mask = pred == c
            if mask.any():
                acc += torch.mode(labels_gt[mask]).values.eq(labels_gt[mask]).sum()
        print(f"[{m:6s}] 聚类准确率 ≈ {acc.item() / N:.3f}")
