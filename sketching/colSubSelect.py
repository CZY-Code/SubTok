"""Greedy Column Subset Selection (CSS).

Implements Algorithm 1 with the incremental update rules of Theorem 4.

Notation (following the paper):
    A            data matrix, shape (m, n).  Columns are the candidates.
    G = A^T A    Gram matrix, shape (n, n).  G[:, i] = A^T A_{:i}.
    f_i = ||G_{:i}||^2   numerator   of the criterion for column i.
    g_i = G_{ii}         denominator of the criterion for column i.
    omega^(r)    the r-th selection vector (a pivoted-Cholesky column).

At iteration t we pick p = argmax_i f_i / g_i, then form

    delta^(t) = G_{:p} - sum_{r<t} omega^(r)_p * omega^(r)
    omega^(t) = delta^(t) / sqrt(delta^(t)_p)

The residual Gram matrix after t picks is
    M^(t) = G - sum_{r<=t} omega^(r) omega^(r)^T
and f, g are exactly the squared column norms / diagonal of M^(t), maintained
incrementally so we never materialise M^(t):

    f <- f - 2 * (omega o (G omega - sum_{r<t}(omega^(r) . omega) omega^(r)))
           + ||omega||^2 (omega o omega)
    g <- g - (omega o omega)

where `o` is the Hadamard (element-wise) product.
"""

import torch

@torch.no_grad()
def greedy_column_subset_selection(
    A: torch.Tensor,
    l: int,
    eps: float = 1e-12,
) -> torch.Tensor:
    """Select ``l`` columns of ``A`` greedily.

    Args:
        A: data matrix of shape ``(m, n)``.
        l: number of columns to select (``l <= n``).
        eps: small constant guarding against division by ~zero pivots
            (rank-deficient / already-explained columns).

    Returns:
        1-D ``LongTensor`` of the ``l`` selected column indices, in the order
        they were chosen.
    """
    m, n = A.shape
    if not 0 < l <= n:
        raise ValueError(f"l must be in (0, n]={n}, got {l}")

    device, dtype = A.device, A.dtype

    # Gram matrix G = A^T A  (n, n).  G[:, i] == A^T A_{:i}.
    G = A.T @ A

    # Line 2: initialise f and g.
    #   f_i = ||G_{:i}||^2 = sum_j G_{ji}^2
    #   g_i = G_{ii}
    f = (G * G).sum(dim=0)          # (n,)
    g = torch.diagonal(G).clone()   # (n,)

    selected = torch.empty(l, dtype=torch.long, device=device)
    # Mask of columns already picked (their ratio is 0/0 -> exclude).
    chosen_mask = torch.zeros(n, dtype=torch.bool, device=device)

    # Stored selection vectors omega^(1..t-1), stacked as rows: (t-1, n).
    omegas = torch.empty(0, n, device=device, dtype=dtype)

    for t in range(l):
        # Line 4: pivot with the largest criterion ratio.
        ratio = f / g.clamp_min(eps)
        ratio = ratio.masked_fill(chosen_mask, float("-inf"))
        p = int(torch.argmax(ratio))
        selected[t] = p
        chosen_mask[p] = True

        # Line 5: delta^(t) = G_{:p} - sum_{r<t} omega^(r)_p * omega^(r)
        delta = G[:, p].clone()
        if omegas.numel() > 0:
            # omegas[:, p] are the p-th entries omega^(r)_p ; weight each row.
            delta -= omegas.T @ omegas[:, p]

        pivot = delta[p]
        if pivot <= eps:
            # Residual is (numerically) zero: remaining columns add nothing.
            selected = selected[: t + 1]
            break

        # Line 6: omega^(t) = delta^(t) / sqrt(delta^(t)_p)
        omega = delta / torch.sqrt(pivot)

        # Line 7 / Theorem 4: incremental update of f and g.
        #   proj = G omega - sum_{r<t} (omega^(r) . omega) omega^(r)
        #        = M^(t-1) omega   (residual Gram applied to omega)
        proj = G @ omega
        if omegas.numel() > 0:
            proj -= omegas.T @ (omegas @ omega)

        f = f - 2.0 * (omega * proj) + (omega @ omega) * (omega * omega)
        g = g - omega * omega

        omegas = torch.cat([omegas, omega.unsqueeze(0)], dim=0)

    return selected


@torch.no_grad()
def greedy_column_subset_selection_batched(
    A: torch.Tensor,
    l: int,
    valid: torch.Tensor | None = None,
    eps: float = 1e-12,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Batched greedy CSS over columns — Gram-free, memory ``O(BB*r*n)``.

    Runs Algorithm 1 independently on ``BB`` data matrices at once. The full
    ``[BB, n, n]`` Gram matrix is never materialised: with ``A`` of shape
    ``(BB, r, n)`` and ``r`` small (e.g. the per-head feature dim ``d_h``),

        f_i = ||G_{:i}||^2 = a_i^T (A A^T) a_i     using P = A A^T   (r x r)
        g_i = G_{ii}       = ||a_i||^2
        G_{:p} = A^T a_p ,  G omega = A^T (A omega)

    so every Gram interaction is realised as an ``A^T(A · )`` product and the
    largest tensors are ``P`` ``(BB, r, r)`` and ``omegas`` ``(BB, l, n)``.

    Args:
        A: ``(BB, r, n)`` batch of data matrices; the ``n`` columns are the
            selection candidates.
        l: number of columns to select per matrix.
        valid: optional ``(BB, n)`` bool mask of selectable columns. Columns
            that are ``False`` (e.g. zero-padding) are never picked. Defaults
            to all-``True``.
        eps: guard against ~zero pivots / division by zero.

    Returns:
        ``(sel, sel_valid)`` where
            sel:       ``(BB, l)`` long, selected column indices per matrix.
                       Slots that could not be filled (exhausted residual or a
                       matrix with fewer than ``l`` selectable columns) are 0.
            sel_valid: ``(BB, l)`` bool, ``True`` exactly where ``sel`` holds a
                       genuine selection.
    """
    BB, r, n = A.shape
    device, dtype = A.device, A.dtype
    l = min(l, n)
    if valid is None:
        valid = torch.ones(BB, n, dtype=torch.bool, device=device)

    bidx = torch.arange(BB, device=device)

    # f_i = a_i^T (A A^T) a_i ,  g_i = ||a_i||^2  — no (BB, n, n) Gram needed.
    P = A @ A.transpose(1, 2)                       # [BB, r, r]
    PA = P @ A                                      # [BB, r, n]
    f = (A * PA).sum(dim=1)                         # [BB, n]
    g = (A * A).sum(dim=1)                          # [BB, n]

    sel = torch.zeros(BB, l, dtype=torch.long, device=device)
    sel_valid = torch.zeros(BB, l, dtype=torch.bool, device=device)
    excluded = ~valid.clone()                       # padded columns are never picked
    omegas = torch.zeros(BB, l, n, device=device, dtype=dtype)
    alive = valid.any(dim=1)                        # [BB] matrices with a candidate left

    for t in range(l):
        # Line 4: per-matrix pivot with the largest criterion ratio.
        ratio = (f / g.clamp_min(eps)).masked_fill(excluded, float("-inf"))
        p = torch.argmax(ratio, dim=1)              # [BB]

        # Line 5: delta = G_{:p} - sum_{r<t} omega^(r)_p omega^(r).
        a_p = A[bidx, :, p]                          # [BB, r] == A[:, :, p]
        delta = torch.einsum('brn,br->bn', A, a_p)   # G_{:p} = A^T a_p
        if t > 0:
            om_p = omegas[:, :t, :].gather(          # omega^(r)_p , [BB, t]
                2, p.view(BB, 1, 1).expand(BB, t, 1)).squeeze(2)
            delta = delta - torch.einsum('bt,btn->bn', om_p, omegas[:, :t, :])

        pivot = delta.gather(1, p.view(BB, 1)).squeeze(1)     # [BB]
        step_ok = alive & (pivot > eps)              # exhausted residual -> stop this matrix
        sel[:, t] = torch.where(step_ok, p, torch.zeros_like(p))
        sel_valid[:, t] = step_ok
        excluded[bidx, p] = True                      # exclude the pick (harmless once dead)
        alive = step_ok                               # once dead, stays dead

        # Line 6: omega = delta / sqrt(pivot); zero-out dead matrices.
        omega = delta / torch.sqrt(pivot.clamp_min(eps)).unsqueeze(1)
        omega = omega * step_ok.unsqueeze(1)

        # Line 7 / Theorem 4: incremental f, g update.  proj = M^(t-1) omega.
        Aomega = torch.einsum('brn,bn->br', A, omega)    # [BB, r]
        proj = torch.einsum('brn,br->bn', A, Aomega)     # G omega = A^T (A omega)
        if t > 0:
            dot = torch.einsum('btn,bn->bt', omegas[:, :t, :], omega)     # [BB, t]
            proj = proj - torch.einsum('bt,btn->bn', dot, omegas[:, :t, :])

        omega_sq = omega * omega
        f = f - 2.0 * (omega * proj) + omega_sq.sum(dim=1, keepdim=True) * omega_sq
        g = g - omega_sq
        omegas[:, t, :] = omega

    return sel, sel_valid


if __name__ == "__main__":
    torch.manual_seed(0)

    # A low-rank-ish matrix so the greedy criterion has clear winners.
    m, n, l = 50, 30, 8
    U = torch.randn(m, 5)
    V = torch.randn(5, n)
    A = U @ V + 0.01 * torch.randn(m, n)

    S = greedy_column_subset_selection(A, l)
    print("selected columns:", S.tolist())

    # Sanity check: reconstruction error of A projected onto span(A[:, S])
    # should be small and should not increase as we add columns.
    def proj_error(cols):
        C = A[:, cols]
        # least-squares projection of A onto range(C)
        sol = torch.linalg.lstsq(C, A).solution
        return torch.norm(A - C @ sol).item()

    for k in range(1, len(S) + 1):
        print(f"  |S|={k:2d}  ||A - P_S A||_F = {proj_error(S[:k]):.4f}")

    # ---- Batched version: must match the per-matrix loop --------------------
    print("\n[batched] equivalence check vs the single-matrix loop")
    torch.manual_seed(1)
    # r >= l keeps every residual well-conditioned (no rank-deficient argmax
    # ties); float64 removes float32 rounding as a confound.
    BB, r, n2, l2 = 6, 12, 20, 5
    Ab = torch.randn(BB, r, n2, dtype=torch.float64)
    # A few padded (zero) columns per matrix, marked invalid.
    valid = torch.ones(BB, n2, dtype=torch.bool)
    valid[:, -3:] = False
    Ab[:, :, -3:] = 0.0

    sel, sel_valid = greedy_column_subset_selection_batched(Ab, l2, valid=valid)
    ok = True
    for b in range(BB):
        ref = greedy_column_subset_selection(Ab[b], l2)      # ignores padded (zero) cols too
        got = sel[b][sel_valid[b]].tolist()
        match = got == ref.tolist()
        ok &= match
        print(f"  matrix {b}: batched={got}  loop={ref.tolist()}  {'OK' if match else 'MISMATCH'}")
    print("all matrices match:" if ok else "MISMATCH DETECTED", ok)

