import os
import torch
from fast_pytorch_kmeans import KMeans
# Multiple heads share a clustering result

def power_method_svd(A, k=None, num_iters=10, eps=1e-12, generator=None):
    """Differentiable SVD via the power method (Algorithm 2).

    Input
    -----
    A : Tensor [B, m, d] with m <= d (the algorithm is stated for m < d
        but degenerates gracefully when m == d).
    k : number of singular components to extract (1 <= k <= m).
        Use k=1 for the top singular triplet only; defaults to m (full SVD).
    num_iters : T, number of power-method iterations per singular vector.

    Returns
    -------
    U : Tensor [B, m, k]   left singular vectors as columns
    S : Tensor [B, k]      singular values (in extraction order, largest first)
    V : Tensor [B, d, k]   right singular vectors as columns
    so that  A ≈ U @ diag(S) @ V^T  when k == m.

    Per Algorithm 2, for i = 1..k:
        v_1     ← random init in R^d
        v_{t+1} ← (A_i^T A_i v_t) / ||A_i^T A_i v_t||_2         {power method}
        V[:, i] ← v_{T+1}
        Σ[i]    ← ||A_i V[:, i]||_2
        U[:, i] ← A_i V[:, i] / Σ[i]
        A_{i+1} ← A_i - Σ[i] U[:, i] V[:, i]^T                  {deflation}

    End-to-end differentiable: only matmul + vector norms, no torch.linalg.svd,
    no in-place updates of `A`.
    """

    B, m, d = A.shape
    if k is None:
        k = m
    if not (1 <= k <= m):
        raise ValueError(f"k must satisfy 1 <= k <= m={m}, got k={k}")

    device, dtype = A.device, A.dtype

    A_curr = A
    U_cols, S_vals, V_cols = [], [], []

    for i in range(k):
        # v_1: random init in R^d, unit-normalized.
        v = torch.randn(B, d, device=device, dtype=dtype, generator=generator)
        v = v / (v.norm(dim=-1, keepdim=True) + eps)

        # Power iteration on A^T A (never materialized): v ← A^T(Av) / ||·||.
        for _ in range(num_iters):
            Av = torch.einsum('...md,...d->...m', A_curr, v)
            AtAv = torch.einsum('...md,...m->...d', A_curr, Av)
            v = AtAv / (AtAv.norm(dim=-1, keepdim=True) + eps)

        # Σ[i] = ||A v||, U[:, i] = A v / Σ[i].
        Av = torch.einsum('...md,...d->...m', A_curr, v)
        sigma = Av.norm(dim=-1)
        u = Av / (sigma.unsqueeze(-1) + eps)

        U_cols.append(u)
        S_vals.append(sigma)
        V_cols.append(v)

        # Skip deflation on the last iteration — A_{k+1} is never used.
        if i != k - 1:
            # A_{i+1} = A_i - σ u v^T   (outer product, broadcast over batch dims).
            A_curr = A_curr - sigma[..., None, None] * u[..., :, None] * v[..., None, :]

    U = torch.stack(U_cols, dim=-1)  # [B, m, k]
    S = torch.stack(S_vals, dim=-1)  # [B, k]
    V = torch.stack(V_cols, dim=-1)  # [B, d, k]

    return U, S, V

@torch.no_grad()
def sketch_anchor_indicesMH(features, m, num_heads=32, generator=None):
    """Multi-head sketching anchor selection with head-wise voting (batched).

    Implements "C Cluster-K Shot" Top-K token selection via low-rank sketching.
    Splits the feature dim D into `num_heads` heads of size d_h = D / num_heads.
    For each image:
      1. K-means cluster the N tokens into C = m clusters (SHARED across heads,
         so every head sees the same cluster membership).
      2. For each head h and cluster c: u ← power_method_svd(A^(h)[J_c], k=1),
         i.e. only the top-1 left singular vector (Rank-1 sketching).
      3. Head-wise voting: within cluster c, head h selects its Top-beta tokens
         by |u[i]| and casts +1 vote for each. Votes accumulate over all heads
         into c ∈ R^N (shape [B, N]).
      4. Global selection: s ← Top-K(|c|, alphaN) over ALL N tokens, with
         alphaN = m * beta. Ties (and empty vote slots) are broken by token L2
         norm, so clusters compete globally rather than each contributing a
         fixed quota.   (beta = SKETCH_TOPK, default 2.)

    All B*m*num_heads per-cluster SVDs are solved in ONE batched call: tokens
    are grouped by cluster and zero-padded to the largest cluster size L_max.
    Zero rows leave the top singular triplet of the real rows unchanged (their
    u-entries are exactly 0), so padded results match the unpadded computation.

    features  : Tensor [B, N, D]
    m         : number of clusters C.
    num_heads : split D into this many heads. D must be divisible by num_heads.
    Returns   : LongTensor [B, m*beta]  (alphaN = m * beta retained tokens).
    """
    # Hyperparameter SKETCH_TOPK = beta: the number of anchors produced by each cluster
    beta = int(os.environ.get("SKETCH_TOPK", 2))

    B, N, D = features.shape
    if D % num_heads != 0:
        raise ValueError(f"D={D} not divisible by num_heads={num_heads}")
    d_h = D // num_heads
    device = features.device
    features_f32 = features.detach().to(torch.float32)
    feat_mh = features_f32.view(B, N, num_heads, d_h)  # [B, N, H, d_h]

    # Shared assignment across heads, one clustering per image. KMeans over the
    # full-D token features replaces the uniform random hash: tokens are grouped
    # into m clusters (n_clusters=m) instead of m random bins. Clusters may come
    # out empty (counts==0); the downstream padding/argmax already handles that.
    # NOTE: KMeans uses its own internal init and ignores `generator`.
    xi = torch.empty(B, N, dtype=torch.long, device=device)
    for b in range(B):
        kmeans = KMeans(n_clusters=m, mode="cosine", verbose=0) 
        xi[b] = kmeans.fit_predict(features_f32[b]).to(torch.long)

    # Group tokens by bin: sort token indices by bin id, then slice each bin
    # out of the sorted order via (start, count) and pad to L_max.
    counts = torch.zeros(B, m, dtype=torch.long, device=device)
    counts.scatter_add_(1, xi, torch.ones_like(xi))

    _, order = torch.sort(xi, dim=1, stable=True)        # [B, N] token ids, bin-grouped
    starts = torch.cumsum(counts, dim=1) - counts        # [B, m]
    L_max = max(int(counts.max()), 1) #L_max: largest bin size

    ar = torch.arange(L_max, device=device)
    valid = ar.view(1, 1, -1) < counts.unsqueeze(-1)                       # [B, m, L_max]
    pos = (starts.unsqueeze(-1) + ar).clamp(max=N - 1)                     # [B, m, L_max]
    tok_idx = torch.gather(order, 1, pos.reshape(B, -1)).reshape(B, m, L_max)

    b_ar = torch.arange(B, device=device)
    A_pad = feat_mh[b_ar[:, None, None], tok_idx]                          # [B, m, L_max, H, d_h]
    A_pad = A_pad * valid[..., None, None]                                 # zero the padded rows
    A_flat = A_pad.permute(0, 1, 3, 2, 4).reshape(B * m * num_heads, L_max, d_h)

    # Algorithm: Each head does Rank-1 sketching independently to obtain the top-1 left singular vector u;
    #       In each cluster, press |u[i]| to get the Top-beta token and cast 1 vote each (head-wise voting).
    # Only the top-1 left singular vectors are required.
    U1, _, _ = power_method_svd(A_flat, k=1, generator=generator)          # [BmH, L_max, 1]
    u1_abs = U1[..., 0].abs().reshape(B, m, num_heads, L_max)              # [B, m, H, L_max]

    # ---- Head-wise voting ----------------------------------------------------
    # For each (image, cluster, head): within the cluster (L_max slots) press |u| to get Top-beta.
    # valid is broadcast to the head dimension; padding/empty slot is recorded as -inf and will never be selected.
    masked = u1_abs.masked_fill(~valid[:, :, None, :], float("-inf"))      # [B, m, H, L_max]
    kk = min(beta, L_max)
    topv, topslot = masked.topk(kk, dim=-1)                                # [B, m, H, kk]

    # slot -> global token id: tok_idx[b, i, slot], gather after broadcasting in the head dimension.
    tok_idx_h = tok_idx[:, :, None, :].expand(B, m, num_heads, L_max)      # [B, m, H, L_max]
    voted_tok = torch.gather(tok_idx_h, 3, topslot)                        # [B, m, H, kk]

    # Only real, positive slots are voted on (topv > 0 excludes -inf and all-zero padding clusters).
    vote_mask = (topv > 0).to(features_f32.dtype)                          # [B, m, H, kk]

    # Cumulative vote vector c ∈ R^{B, N}: c[J_c[I*]] += 1, summed across heads.
    c = torch.zeros(B, N, dtype=features_f32.dtype, device=device)
    c.scatter_add_(1, voted_tok.reshape(B, -1).clamp_(min=0),
                   vote_mask.reshape(B, -1))                               # [B, N]

    # Global Top-alphaN selection: s ← Top-K(|c|, alphaN), alphaN = m * beta.
    # Use the L2 norm of the token to make a tie-break of the same vote (the 0-vote position is also backfilled with the high-norm token accordingly),
    # Normalizing to [0,1) ensures that the norm never crosses the integer difference.
    norms = features_f32.norm(dim=-1)                                      # [B, N]
    nmin = norms.amin(dim=1, keepdim=True)
    nmax = norms.amax(dim=1, keepdim=True)
    norm01 = (norms - nmin) / (nmax - nmin + 1e-12)                        # [B, N] in [0,1]
    score = c + 0.999 * norm01                                            # The main order is based on the number of votes, and the order is based on the norm.

    K = min(m * beta, N)
    s = torch.topk(score, k=K, dim=1).indices                             # [B, m*beta]
    return s
