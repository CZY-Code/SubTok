import os
import torch

try:  # package import (e.g. `from .sketchingV7 import ...`)
    from .colSubSelect import greedy_column_subset_selection_batched
    from .multiViewClustering import multi_view_subspace_clustering
except ImportError:  # direct run (`python sketching/sketchingV7.py`)
    from colSubSelect import greedy_column_subset_selection_batched
    from multiViewClustering import multi_view_subspace_clustering


@torch.no_grad()
def sketch_anchor_indicesMH(features, m, num_heads=32, generator=None):
    """Multi-head sketching anchor selection with head-wise voting (batched).

    Implements "C Cluster-K Shot" Top-K token selection via low-rank sketching.
    Splits the feature dim D into `num_heads` heads of size d_h = D / num_heads.
    For each image:
      1. Head-wise K-means: reshape tokens to [B, H, N, d_h] and cluster each
         head INDEPENDENTLY into C = m clusters (over that head's own d_h
         features), yielding per-head assignments xi of shape [B, H, N]. Every
         head therefore has its own cluster membership.
      2. For each head h and cluster c: run Greedy Column Subset Selection
         on A^(h)[J_c]^T (cluster tokens as candidate columns), picking the
         beta tokens that best span the cluster's token subspace.
      3. Head-wise voting: within cluster c, head h casts +1 vote for each of
         its beta CSS-selected tokens. Votes accumulate over all heads into
         c ∈ R^N (shape [B, N]).
      4. Global selection: s ← Top-K(|c|, alphaN) over ALL N tokens, with
         alphaN = m * beta. Ties (and empty vote slots) are broken by token L2
         norm, so clusters compete globally rather than each contributing a
         fixed quota.   (beta = SKETCH_TOPK, default 2.)

    Per-cluster selection loops over (image, head, cluster): tokens are grouped
    by cluster and each cluster's real tokens (transposed to [d_h, count]) are
    fed to greedy_column_subset_selection, which returns the in-cluster indices
    of the chosen tokens.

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
    # L2 normalize the features of each head so that subsequent clustering/SVD can be performed on the unit sphere
    # feat_mh = torch.nn.functional.normalize(feat_mh, p=2, dim=-1)

    # Multi-view subspace clustering. Treat H heads as H views and merge them into a set
    # Consensus clustering (no reliance on KMeans; spectral clustering has pure torch KMeans fallback internally). every picture
    # Get the consensus label of [N] and broadcast it to all heads, so xi[b, h] is the same for all h.
    xi = torch.empty(B, num_heads, N, dtype=torch.long, device=device)
    for b in range(B):
        labels = multi_view_subspace_clustering(
            feat_mh[b].permute(1, 0, 2),  # [H, N, d_h]: one view per head
            n_clusters=m,
            method="lsr",
        ).to(torch.long)                  # [N] Consensus division
        xi[b] = labels.unsqueeze(0).expand(num_heads, N)

    # Group tokens by (head, cluster): sort token ids by cluster within each
    # head, then slice each cluster out via (start, count) and pad to L_max.
    counts = torch.zeros(B, num_heads, m, dtype=torch.long, device=device)
    counts.scatter_add_(2, xi, torch.ones_like(xi))                        # [B, H, m]

    _, order = torch.sort(xi, dim=2, stable=True)        # [B, H, N] token ids, cluster-grouped
    starts = torch.cumsum(counts, dim=2) - counts        # [B, H, m]
    L_max = max(int(counts.max()), 1)                    # largest (head, cluster) size

    ar = torch.arange(L_max, device=device)
    valid = ar.view(1, 1, 1, -1) < counts.unsqueeze(-1)                    # [B, H, m, L_max]
    pos = (starts.unsqueeze(-1) + ar).clamp(max=N - 1)                     # [B, H, m, L_max]
    tok_idx = torch.gather(
        order, 2, pos.reshape(B, num_heads, -1)
    ).reshape(B, num_heads, m, L_max)                                      # [B, H, m, L_max]

    # Gather each head's own features for its clustered tokens.
    b_ar = torch.arange(B, device=device)[:, None, None, None]
    h_ar = torch.arange(num_heads, device=device)[None, :, None, None]
    A_pad = feat_mh[b_ar, tok_idx, h_ar]                                   # [B, H, m, L_max, d_h]
    A_pad = A_pad * valid[..., None]                                       # zero the padded rows

    # Algorithm: Each head independently performs greedy column subset selection (Greedy CSS) within each cluster.
    #       Treat the tokens in the cluster as candidate "columns" (A = tokens^T, shape [d_h, count]),
    #       Greedily select the beta tokens that can best form the token subspace of the cluster, and cast 1 vote each.
    #       (head-wise voting). Replaces the original Rank-1 SVD + Top-|u| selection.
    #
    # All B*H*m clusters are solved in one call with ONE batched CSS: flatten each (b,h,c) into
    # A batch element (BB = B*H*m), the candidate "column" is the L_max slots of the cluster, padding
    # If slot is masked with valid, it will never be selected.
    kk = min(beta, L_max)
    BHm = B * num_heads * m
    # A: [BB, d_h, L_max] - token of each cluster as candidate column (transposed).
    A_css = A_pad.reshape(BHm, L_max, d_h).transpose(1, 2)                 # [BB, d_h, L_max]
    valid_css = valid.reshape(BHm, L_max)                                  # [BB, L_max]
    sel, sel_valid = greedy_column_subset_selection_batched(
        A_css, kk, valid=valid_css)                                       # [BB, kk] each

    # topslot: local subscript (0..L_max-1) in the selected cluster for each (b, h, c); fill in 0 for invalid bits.
    topslot = sel.reshape(B, num_heads, m, kk)                            # [B, H, m, kk]

    # Only slots that are actually selected will vote (sel_valid masks residual exhaustion/empty clusters/padding).
    vote_mask = sel_valid.reshape(B, num_heads, m, kk).to(features_f32.dtype)

    # slot (local subscript within the cluster) -> global token id: tok_idx[b, h, c, slot], gather directly.
    voted_tok = torch.gather(tok_idx, 3, topslot)                         # [B, H, m, kk]

    # Cumulative vote vector c ∈ R^{B, N}: c[J_c[I*]] += 1, summed across head and cluster.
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
    s = torch.topk(input=score, k=K, dim=1).indices                       # [B, m*beta]
    return s

if __name__ == "__main__":
    B, N, D = 2, 100, 128
    m = 8
    num_heads = 4
    features = torch.randn(B, N, D)
    anchors = sketch_anchor_indicesMH(features, m, num_heads=num_heads)
    print(anchors.shape)