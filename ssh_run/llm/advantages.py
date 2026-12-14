"""Polarity coefficients with either a per-question mean or fixed reward baseline."""
import torch
from .common import ARMS, FIXED_HALF_BASELINE, GROUP_MEAN_BASELINE


@torch.no_grad()
def shape_advantages(rewards, group_size, arm, baseline=GROUP_MEAN_BASELINE):
    r = torch.as_tensor(rewards, dtype=torch.float32).detach()
    if r.ndim != 1 or not len(r) or len(r) % group_size:
        raise ValueError("Rewards must be a nonempty flat bank of complete contiguous groups")
    if not torch.all((r == 0) | (r == 1)):
        raise ValueError("Expected binary verifier rewards")
    groups = r.reshape(-1, group_size)
    means = groups.mean(dim=1, keepdim=True)
    if baseline == GROUP_MEAN_BASELINE:
        a = (groups - means).flatten()
    elif baseline == FIXED_HALF_BASELINE:
        a = r - 0.5
    else:
        raise ValueError(f"Unknown advantage baseline: {baseline}")
    wp, wn = ARMS[arm]
    b = torch.where(a > 0, wp * a, torch.where(a < 0, wn * a, torch.zeros_like(a)))
    a_abs, b_abs = a.abs().mean(), b.abs().mean()
    signal = bool(b_abs.item() > 0)
    shaped = b.detach()  # Direct B: no magnitude matching, second centering or normalization.
    stats = {"advantage_baseline": baseline, "a_mean_abs": a_abs.item(), "b_before_scale_mean_abs": b_abs.item(),
             "b_mean_abs": shaped.abs().mean().item(), "rescale": 1.0,
             "all_correct_groups": int((means == 1).sum()), "all_wrong_groups": int((means == 0).sum()),
             "zero_signal_groups": int((shaped.reshape_as(groups) == 0).all(dim=1).sum()),
             "groups": len(groups), "has_signal": signal}
    stats.update(mixed_groups=int(((means > 0) & (means < 1)).sum()),
                 all_correct_rate=float((means == 1).float().mean()),
                 all_wrong_rate=float((means == 0).float().mean()),
                 mixed_group_rate=float(((means > 0) & (means < 1)).float().mean()),
                 zero_signal_reason=None if signal else "all shaped advantages are zero")
    return a, shaped, stats
