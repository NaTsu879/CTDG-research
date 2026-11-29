import torch
from torch import nn
from models.CRAFT import CRAFT


class MassAwareSoftmax(nn.Module):
    """
    Lp-normalised exponential attention weights of Mass-Aware Attention (MAA, arXiv 2607.22781): with
    alpha = softmax(scores), the weights are alpha / ||alpha||_p. p = 1 is the softmax; for p > 1 the weights sum to more
    than one when several history entries match, so the attention output keeps part of the evidence mass that softmax
    normalises away. Same formula as mass_aware_softmax in the authors' repository (models/mass_aware.py).
    """

    def __init__(self, power, dim=-1):
        super(MassAwareSoftmax, self).__init__()
        if power < 1.0:
            raise ValueError('the MAA normalization power must be at least one')
        self.power = float(power)
        self.dim = dim

    def forward(self, scores):
        weights = torch.softmax(scores, dim=self.dim)
        if self.power == 1.0:
            return weights
        stable = weights.float()
        denominator = stable.pow(self.power).sum(dim=self.dim, keepdim=True).clamp_min(
            torch.finfo(stable.dtype).tiny).pow(1.0 / self.power)
        return (stable / denominator).to(weights.dtype)


class CRAFT_MAA(CRAFT):
    """
    CRAFT with Mass-Aware Attention: the original CRAFT (models/CRAFT.py, unchanged) with the softmax of every
    cross-attention layer replaced by MAA's Lp normalisation. Everything else (query/key/value projections, heads,
    feed-forward blocks, position embeddings, time and repeat encodings, scorer, training) is CRAFT's, so this is the
    MAA baseline under this repository's protocol.
    """

    def __init__(self, *args, maa_power=1.1, **kwargs):
        super(CRAFT_MAA, self).__init__(*args, **kwargs)
        self.maa_power = float(maa_power)
        for layer in self.cross_attention.layer:
            layer.multi_head_attention.softmax = MassAwareSoftmax(self.maa_power, dim=-1)
