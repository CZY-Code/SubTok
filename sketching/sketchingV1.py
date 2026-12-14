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
def sketch_anchor_indicesMH(features, m, num_heads=32, mode="1shot1vec", generator=None):
    """Multi-head sketching anchor selection (fully batched).

    Splits the feature dim D into `num_heads` heads of size d_h = D / num_heads.
    For each image:
      1. Hash every token uniformly into one of m bins (SHARED across heads, so
         the per-head S matrices share the same column-sparsity pattern and can
         be averaged meaningfully).
      2. For each head h and bin i: SVD of A^(h)[I_i] → place |u_1^(h,i)| at
         columns I_i of head h's S' matrix (and |hat_u^(h,i)| for S'' when
         mode='1shot2vec').
      3. Average |S'| over the `num_heads` heads → S'_avg of shape [m, N].
         Same for |S''| when applicable.
      4. anchor_i = argmax_j |S_avg[i, j]| — exactly the per-row argmax used in
         sketching/plotSketching.py, but on the head-averaged S.

    All B*m*num_heads per-bin SVDs are solved in ONE batched call: tokens are
    grouped by bin and zero-padded to the largest bin size L_max. Zero rows
    leave the top singular triplets of the real rows unchanged (their u-entries
    are exactly 0), so the per-bin results match the unpadded computation.

    features  : Tensor [B, N, D]
    m         : number of bins.
    num_heads : split D into this many heads. D must be divisible by num_heads.
    Returns   : LongTensor [B, m] (1shot1vec) or [B, 2m] (1shot2vec).
    """
    if mode not in {"1shot1vec", "1shot2vec"}:
        raise ValueError(f"unknown sketching mode {mode!r}")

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
        kmeans = KMeans(n_clusters=m, mode="euclidean", verbose=0)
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

    def _anchors_from(u_abs_sum):
        """u_abs_sum: [B, m, L_max] head-summed |u| per bin slot → [B, m] anchors.
        Equivalent to argmax over the head-averaged S row (bins partition the
        tokens, so the row argmax lives inside the bin); -1 for empty/zero rows."""
        masked = u_abs_sum.masked_fill(~valid, float("-inf"))
        row_max, best_slot = masked.max(dim=-1) #Find the coordinate with the largest left singular value vector among m bins, where the maximum length of each bin is L_max
        anchors = torch.gather(tok_idx, 2, best_slot.unsqueeze(-1)).squeeze(-1)
        return torch.where(row_max > 0, anchors, torch.full_like(anchors, -1))

    # A single hyperparameter SKETCH_TOPK controls the SVD behavior and the number of anchors output per bucket:
    #   == 1: only take the top-1 singular vector (1shot1vec), 1 anchor per bucket, return [B, m]
    #   >= 2: power method extracts top-K components (1shot2vec), and the second anchor is sampled by s_k^2 within top-K
    #   == 0 : accurate torch.linalg.svd full spectrum (1shot2vec), the second anchor is sampled within the full spectrum
    topk = int(os.environ.get("SKETCH_TOPK", 2))

    if topk == 1:
        # Only the top-left singular vector is needed.
        U1, _, _ = power_method_svd(A_flat, k=1, generator=generator)      # [BmH, L_max, 1]
        u1_abs = U1[..., 0].abs().reshape(B, m, num_heads, L_max)
        first_anchors = _anchors_from((u1_abs * valid[:, :, None, :]).sum(dim=2))
        return _backfill_norm(first_anchors, features_f32)

    # Here's 1shot2vec: both paths return U [BmH, L_max, r] and s [BmH, r],
    # Therefore, the downstream first/second anchor selection logic is completely consistent and does not need to be changed.
    if topk >= 2:
        # Extract only the first K singular components, K = min(L_max, d_h, SKETCH_TOPK), avoiding torch.linalg.svd completely.
        # The second anchor is instead sampled by s_k^2 in the top-K energy (the s_k^2 mass is inherently concentrated in the dominant component).
        K_cap = min(L_max, d_h, topk)
        U, s, _ = power_method_svd(A_flat, k=K_cap, generator=generator)
    else:
        # topk == 0: Exact full spectrum decomposition.
        U, s, _ = torch.linalg.svd(A_flat, full_matrices=False)  # [BmH, L_max, r], [BmH, r]

    u1_abs = U[..., 0].abs().reshape(B, m, num_heads, L_max)
    first_anchors = _anchors_from((u1_abs * valid[:, :, None, :]).sum(dim=2)) #.sum(dim=2)) performs singular value summation in the head dimension

    # Second anchor: sample k in {1..r_bin-1} with prob ∝ s_k^2, where
    # r_bin = min(|I_i|, d_h) is the true rank bound of the unpadded bin
    # (padded zero rows only append zero singular values — mask them out).
    # Under the power path r = K_cap (top-K), k_valid will be further truncated by r, that is, only sampled within top-K.
    r = s.shape[-1]
    if r < 2:
        second_anchors = torch.full_like(first_anchors, -1)
    else:
        r_bin = counts.clamp(max=d_h).unsqueeze(-1).expand(B, m, num_heads).reshape(-1)
        k_valid = torch.arange(1, r, device=device).unsqueeze(0) < r_bin.unsqueeze(1)
        weights = (s[:, 1:] ** 2) * k_valid                                # [BmH, r-1]
        total = weights.sum(dim=1)
        ok = total > 0                       # bins with <2 real rows / zero tail are skipped
        probs = torch.where(ok.unsqueeze(1), weights, torch.ones_like(weights))
        probs = probs / probs.sum(dim=1, keepdim=True)
        k = torch.multinomial(probs, 1, generator=generator).squeeze(1) + 1  # [BmH]
        u2_abs = torch.gather(U, 2, k.view(-1, 1, 1).expand(-1, L_max, 1)).squeeze(-1).abs()
        u2_abs = (u2_abs * ok.unsqueeze(1)).reshape(B, m, num_heads, L_max)
        second_anchors = _anchors_from((u2_abs * valid[:, :, None, :]).sum(dim=2))

    anchors = torch.cat([first_anchors, second_anchors], dim=1)            # [B, 2m]
    return _backfill_norm(anchors, features_f32)


def _backfill_norm(anchors, feats):
    """Dedupe each row of `anchors` [B, K] (keeping the first occurrence of
    every valid index) and back-fill -1 / duplicate slots with the
    highest-L2-norm unused tokens of feats [B, N, D], in slot order.
    Used by sketch_anchor_indicesMH; mirrors the helper inside
    sketch_anchor_indices for the single-head case.
    """
    B, K = anchors.shape
    N = feats.shape[1]
    device = anchors.device

    is_valid = anchors >= 0
    safe = anchors.clamp(min=0)
    slots = torch.arange(K, device=device).expand(B, K)

    # first_slot[b, t] = earliest slot holding token t (K if never held).
    first_slot = torch.full((B, N), K, dtype=torch.long, device=device)
    first_slot.scatter_reduce_(1, safe,
                               torch.where(is_valid, slots, torch.full_like(slots, K)),
                               reduce="amin")
    is_first = is_valid & (torch.gather(first_slot, 1, safe) == slots)
    kept = torch.where(is_first, anchors, torch.full_like(anchors, -1))

    # Fill the j-th hole of each row with the j-th largest-norm unused token.
    holes = kept < 0
    norms = feats.norm(dim=-1).masked_fill(first_slot < K, float("-inf"))
    fill_order = torch.argsort(norms, dim=1, descending=True)              # [B, N]
    hole_rank = (torch.cumsum(holes.long(), dim=1) - 1).clamp(min=0)
    fill_vals = torch.gather(fill_order, 1, hole_rank)
    return torch.where(holes, fill_vals, kept)