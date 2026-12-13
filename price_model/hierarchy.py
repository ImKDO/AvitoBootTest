"""One offer decision per mention, then a softmax over its exact surfaces."""
import numpy as np
import torch
from torch.nn import functional as F


MONEY_LOSS_WEIGHT = 0.2


def grouped_logits(logits, groups, exact=None, weak=None):
    """Use complete chats. A group is a single mention, not a normalized number.

    Return the original two-column API for detection and conditional ranking.
    Column 0 is the offer logit shared across variants. Column 1 allocates the
    mention's rank mass between variants, preventing a bonus for more spellings.
    Unknown money labels do not contribute to the auxiliary objective.
    """
    if logits.shape != (len(groups), 3):
        raise ValueError("Expected three outputs per candidate in services_v2")
    positions = np.flatnonzero(groups >= 0)
    zero = logits[:, 2].sum() * 0.
    probs = logits.new_full((len(groups),), float("nan"))
    if not len(positions):
        return logits[:, :2], zero, probs
    keys, inverse = np.unique(groups[positions], return_inverse=True)
    loc = torch.as_tensor(positions, dtype=torch.long, device=logits.device)
    ids = torch.as_tensor(inverse.reshape(-1), dtype=torch.long, device=logits.device)
    count = len(keys)

    def highest(values):
        return values.new_full((count,), -torch.inf).scatter_reduce(
            0, ids, values, reduce="amax", include_self=False)

    def total(values):
        return values.new_zeros(count).scatter_add(0, ids, values)

    offer, boundary, money = logits[loc].unbind(1)
    monetary = total(money) / total(torch.ones_like(money))
    willingness = highest(offer)
    # logit(sigmoid(monetary) * sigmoid(willingness)), stable at both extremes.
    joint = monetary + willingness - torch.logsumexp(
        torch.stack((torch.zeros_like(monetary), monetary, willingness)), dim=0)
    shifted = boundary - highest(boundary.detach())[ids]
    local = shifted - total(shifted.exp()).log()[ids]
    adjusted = logits[:, :2].index_copy(0, loc, torch.stack((joint[ids], joint[ids] + local), dim=1))
    probs[loc] = monetary.detach().sigmoid()[ids]

    aux = zero
    if exact is not None:
        hints = torch.tensor(weak, device=logits.device, dtype=logits.dtype)[loc]
        # An exact training match overrides a conflicting heuristic. NONE alone
        # says nothing about whether a particular number is an amount of money.
        targets = highest(torch.where(exact[loc].eq(1), 1., hints.nan_to_num(nan=-1.)))
        known = targets.ge(0)
        terms = F.binary_cross_entropy_with_logits(monetary, targets.clamp_min(0.), reduction="none")
        aux = (terms * known).sum() / known.sum().clamp_min(1)
    return adjusted, aux, probs
