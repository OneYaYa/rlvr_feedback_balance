"""Group-centered polarity coefficients, without magnitude matching or rescaling."""
import torch
from .common import ARMS


@torch.no_grad()
def shape_advantages(rewards, group_size, arm):
    r = torch.as_tensor(rewards, dtype=torch.float32).detach()
    if r.ndim != 1 or not len(r) or len(r) % group_size:
        raise ValueError("Rewards must be a nonempty flat bank of complete contiguous groups")
    if not torch.all((r == 0) | (r == 1)):
        raise ValueError("Expected binary verifier rewards")
    groups = r.reshape(-1, group_size)
    a = (groups - groups.mean(dim=1, keepdim=True)).flatten()
    wp, wn = ARMS[arm]
    b = torch.where(a > 0, wp * a, torch.where(a < 0, wn * a, torch.zeros_like(a)))
    a_abs, b_abs = a.abs().mean(), b.abs().mean()
    signal = bool(b_abs.item() > 0)
    shaped = b.detach()  # Direct B: no magnitude matching, second centering or normalization.
    means = groups.mean(dim=1)
    stats = {"a_mean_abs": a_abs.item(), "b_before_scale_mean_abs": b_abs.item(),
             "b_mean_abs": shaped.abs().mean().item(), "rescale": 1.0,
             "all_correct_groups": int((means == 1).sum()), "all_wrong_groups": int((means == 0).sum()),
             "zero_signal_groups": int(((means == 0) | (means == 1)).sum()),
             "groups": len(groups), "has_signal": signal}
    stats.update(mixed_groups=int(((means > 0) & (means < 1)).sum()),
                 all_correct_rate=float((means == 1).float().mean()),
                 all_wrong_rate=float((means == 0).float().mean()),
                 mixed_group_rate=float(((means > 0) & (means < 1)).float().mean()),
                 zero_signal_reason=None if signal else "all groups homogeneous (all correct or all wrong)")
    return a, shaped, stats
