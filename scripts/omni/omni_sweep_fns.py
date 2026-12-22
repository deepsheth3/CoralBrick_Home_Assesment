"""lloyd_batched, copied verbatim from omni_sweep.py."""
import torch


def lloyd_batched(X, C, max_iters=300, tol=1e-6):
    """Repo LloydMaxCalibrator.fit, batched over rows of X (B, N): equal-bin init on sorted data, nearest-centroid
    assignment (argmin |x-c|), centroid = mean of assigned (empty keeps old), stop per fit when max shift < tol."""
    B, N = X.shape
    xs = X.sort(dim=1).values
    bs = N // C
    cent = torch.stack([xs[:, i * bs:(i + 1) * bs].mean(1) for i in range(C)], 1)
    active = torch.ones(B, dtype=torch.bool, device=X.device)
    ones = torch.ones_like(X)
    for _ in range(max_iters):
        a = (X.unsqueeze(2) - cent.unsqueeze(1)).abs().argmin(2)
        s = torch.zeros(B, C, device=X.device).scatter_add_(1, a, X)
        n = torch.zeros(B, C, device=X.device).scatter_add_(1, a, ones)
        new = torch.where(n > 0, s / n.clamp(min=1), cent)
        shift = (new - cent).abs().amax(1)
        cent = torch.where(active.unsqueeze(1), new, cent)
        active = active & (shift >= tol)
        if not active.any():
            break
    return cent.sort(1).values


