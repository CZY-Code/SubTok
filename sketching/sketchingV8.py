import os
import torch

try:  # package import (e.g. `from .sketchingV8 import ...`)
    from .colSubSelect import greedy_column_subset_selection_batched
except ImportError:  # direct run (`python sketching/sketchingV8.py`)
    from colSubSelect import greedy_column_subset_selection_batched

# Completely abandon KMeans: no longer clustering, directly do greedy column subsets of the two-dimensional token matrix of each head
# Select (Greedy CSS) and vote across the head.

@torch.no_grad()
def sketch_anchor_indicesMH(features, m, num_heads=32, generator=None):
    """Multi-head sketching anchor selection with head-wise voting (batched).

    Cluster-free variant. Splits the feature dim D into `num_heads` heads of
    size d_h = D / num_heads. For each image:
      1. Head-wise CSS: reshape tokens to [B, H, N, d_h] and treat every head's
         N tokens as the candidate COLUMNS of a matrix A^(h) ∈ R^{d_h x N}. Run
         Greedy Column Subset Selection to pick the alphaN tokens that best span
         that head's token subspace. No clustering is performed.
      2. Head-wise voting: each head h casts +1 vote for each of its alphaN
         CSS-selected tokens. Votes accumulate over all heads into c ∈ R^N
         (shape [B, N]).
      3. Global selection: s ← Top-K(c, alphaN) over ALL N tokens, with
         alphaN = m * beta. Ties (and empty vote slots) are broken by token L2
         norm, so tokens compete globally by how many heads voted for them.
         (beta = SKETCH_TOPK, default 2.)

    All B*H heads are solved with ONE batched CSS call: each (b, h) is flattened
    into a batch element (BB = B*H) whose candidate columns are that head's N
    tokens.

    features  : Tensor [B, N, D]
    m         : controls the retained-token budget alphaN = m * beta.
    num_heads : split D into this many heads. D must be divisible by num_heads.
    Returns   : LongTensor [B, m*beta]  (alphaN = m * beta retained tokens).
    """
    # Hyperparameter SKETCH_TOPK = beta: together with m, determine the number of tokens to keep alphaN = m * beta.
    beta = int(os.environ.get("SKETCH_TOPK", 2))

    B, N, D = features.shape
    if D % num_heads != 0:
        raise ValueError(f"D={D} not divisible by num_heads={num_heads}")
    d_h = D // num_heads
    device = features.device
    features_f32 = features.detach().to(torch.float32)
    feat_mh = features_f32.view(B, N, num_heads, d_h)  # [B, N, H, d_h]

    # The number of anchors retained by each head alphaN = m * beta (not exceeding N).
    alphaN = min(m * beta, N)

    # Algorithm: Each head independently performs greedy column subset selection (Greedy CSS) for all N tokens.
    #       Treat tokens as candidate "columns" (A^(h) = tokens^T, shape [d_h, N]), and select greedily
    #       The alphaN tokens that can best form the head token subspace will each receive 1 vote.
    #
    # All B*H heads are solved in one call using ONE batched CSS: flatten each (b, h) into one
    # Batch element (BB = B*H), the candidate "column" is the N tokens of the head; no padding, all valid.
    BH = B * num_heads
    # A: [BB, d_h, N] - The token of each head is used as a candidate column (transposed).
    A_css = feat_mh.permute(0, 2, 3, 1).reshape(BH, d_h, N)               # [BB, d_h, N]
    sel, sel_valid = greedy_column_subset_selection_batched(A_css, alphaN)  # [BB, alphaN]

    # sel: global token id (0..N-1) selected for each (b, h); invalid bits (residual exhaustion) are determined by
    # sel_valid blocks and does not participate in voting.
    voted_tok = sel.reshape(B, num_heads, alphaN)                         # [B, H, alphaN]
    vote_mask = sel_valid.reshape(B, num_heads, alphaN).to(features_f32.dtype)

    # Accumulate vote vectors c ∈ R^{B, N}: c[selected] += 1, summed across heads.
    c = torch.zeros(B, N, dtype=features_f32.dtype, device=device)
    c.scatter_add_(1, voted_tok.reshape(B, -1).clamp_(min=0),
                   vote_mask.reshape(B, -1))                              # [B, N]

    # Global Top-alphaN selection: s <- Top-K(c, alphaN). Use the token L2 norm
    # to break ties between equal vote counts.
    # tie-break (0 vote positions are also backfilled with high-norm tokens accordingly), normalized to [0,1) to ensure that the norm is always
    # Do not cross a whole number of votes.
    norms = features_f32.norm(dim=-1)                                     # [B, N]
    nmin = norms.amin(dim=1, keepdim=True)
    nmax = norms.amax(dim=1, keepdim=True)
    norm01 = (norms - nmin) / (nmax - nmin + 1e-12)                       # [B, N] in [0,1]
    score = c + 0.999 * norm01                                           # The main order is based on the number of votes, and the order is based on the norm.

    K = min(m * beta, N)
    s = torch.topk(input=score, k=K, dim=1).indices                      # [B, m*beta]
    return s

if __name__ == "__main__":
    B, N, D = 2, 100, 128
    m = 8
    num_heads = 4
    features = torch.randn(B, N, D)
    anchors = sketch_anchor_indicesMH(features, m, num_heads=num_heads)
    print(anchors.shape)
