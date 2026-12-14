import os
import torch
from fast_pytorch_kmeans import KMeans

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
    """Multi-head sketching anchor selection (fully batched).

    Splits the feature dim D into `num_heads` heads of size d_h = D / num_heads.
    For each image:
      1. Hash every token uniformly into one of m bins (SHARED across heads, so
         the per-head S matrices share the same column-sparsity pattern and can
         be averaged meaningfully).
      2. For each head h and bin i: u ← power_method_svd(A^(h)[I_i], k=1),
         i.e. only the top-1 left singular vector. Place |u_1^(h,i)| at
         columns I_i of head h's S' matrix.
      3. Sum |S'| over the `num_heads` heads → S'_sum of shape [m, N].
      4. For each bin i: I* ← Top-K_j(|S'_sum[i, j]|, beta) — take the `beta`
         tokens with the largest head-summed |u_1|, giving beta anchors per bin.
         (beta = SKETCH_TOPK, default 2.)

    All B*m*num_heads per-bin SVDs are solved in ONE batched call: tokens are
    grouped by bin and zero-padded to the largest bin size L_max. Zero rows
    leave the top singular triplets of the real rows unchanged (their u-entries
    are exactly 0), so the per-bin results match the unpadded computation.

    features  : Tensor [B, N, D]
    m         : number of bins.
    num_heads : split D into this many heads. D must be divisible by num_heads.
    Returns   : LongTensor [B, m*beta]  (beta = SKETCH_TOPK anchors per bin).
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

    def _topk_anchors_from(u_abs_sum, beta):
        """u_abs_sum: [B, m, L_max] head-summed |u_1| per bin slot.
        For each bin, take the Top-`beta` slots by value → [B, m, beta] token
        indices (bins partition the tokens, so the row Top-K lives inside the
        bin). Slots that are padded / non-positive become -1 (back-filled
        downstream). Implements  I* ← Top-K_i(|u[i]|, beta)  over |u_1|."""
        masked = u_abs_sum.masked_fill(~valid, float("-inf"))              # [B, m, L_max]
        kk = min(beta, L_max)
        topv, topslot = masked.topk(kk, dim=-1)                           # [B, m, kk]
        anchors = torch.gather(tok_idx, 2, topslot)                       # [B, m, kk]
        anchors = torch.where(topv > 0, anchors, torch.full_like(anchors, -1))
        if kk < beta:  # tiny bins: pad the missing anchor slots with -1
            pad = anchors.new_full((B, m, beta - kk), -1)
            anchors = torch.cat([anchors, pad], dim=-1)
        return anchors                                                    # [B, m, beta]


    # Algorithm: u ← power_method_svd(X, k=1) only takes the top-1 left singular vector;
    #       I* ← Top-K_i(|u[i]|, beta) —— Take the first beta tokens in the bucket according to the absolute value of |u_1|,
    # Replaces the original approach of "doing top-K truncated SVD on the token matrix and sampling the second anchor from other singular vectors".
    # Only the top-1 left singular vectors are required.
    U1, _, _ = power_method_svd(A_flat, k=1, generator=generator)          # [BmH, L_max, 1]
    u1_abs = U1[..., 0].abs().reshape(B, m, num_heads, L_max)
    u1_head_sum = (u1_abs * valid[:, :, None, :]).sum(dim=2)               # [B, m, L_max], summed in head dimension

    anchors = _topk_anchors_from(u1_head_sum, beta).reshape(B, m * beta)   # [B, m*beta]
    return _backfill_norm(anchors, features_f32)


def _backfill_norm(anchors, feats):
    """Back-fill the -1 slots of `anchors` [B, K] with the highest-L2-norm
    tokens of feats [B, N, D] that are not already selected, in slot order.

    No dedup needed: KMeans assigns each token to exactly one bin, and the
    per-bin Top-beta picks distinct slots within a bin, so every valid (>=0)
    anchor in a row is already token-disjoint. Only empty / too-small bins
    leave -1 holes to fill.
    """
    B, K = anchors.shape
    N = feats.shape[1]
    device = anchors.device

    is_valid = anchors >= 0
    safe = anchors.clamp(min=0)

    # used[b, t] = True if token t is already a (valid) anchor in row b.
    # scatter_add over is_valid is duplicate-safe: invalid slots (safe=0)
    # add 0, so token 0 is only marked used when it is a real anchor.
    used = torch.zeros(B, N, dtype=torch.long, device=device)
    used.scatter_add_(1, safe, is_valid.long())
    used = used > 0

    # Fill the j-th hole of each row with the j-th largest-norm unused token.
    holes = ~is_valid
    norms = feats.norm(dim=-1).masked_fill(used, float("-inf"))
    fill_order = torch.argsort(norms, dim=1, descending=True)              # [B, N]
    hole_rank = (torch.cumsum(holes.long(), dim=1) - 1).clamp(min=0)
    fill_vals = torch.gather(fill_order, 1, hole_rank)
    return torch.where(holes, fill_vals, anchors)