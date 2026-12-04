import torch
from models.CRAFTV9 import CRAFTV9


class CRAFTV9_POS(CRAFTV9):
    """
    Ablation of CRAFTV9: the history evidence decays with the ORDER of the history entries instead of their elapsed time.

    CRAFT never reads the times of the source's history entries; time enters only through each entry's position in the
    window. CRAFTV9 decays every (history entry, candidate) affinity with the real elapsed time at learned scales. This
    variant keeps CRAFTV9 identical except that the decay variable is the entry's rank from the newest (0 for the most
    recent, 1 for the one before, ...), so it sees order but not time, as CRAFT does. The candidate's own time feature
    (time since its last interaction) is unchanged. Comparing it with CRAFTV9 measures what real elapsed time adds.
    """

    def latent_affinity(self, history_emb, candidate_emb, valid_mask, normalized_elapsed):
        # the history window is left-aligned (padding on the right), so the newest valid entry is the last valid one
        valid = valid_mask.long()
        length = valid.sum(dim=-1, keepdim=True)
        index = torch.arange(valid_mask.shape[1], device=valid_mask.device).unsqueeze(0)
        rank_from_newest = ((length - 1 - index).clamp(min=0) * valid).float()
        return super(CRAFTV9_POS, self).latent_affinity(history_emb, candidate_emb, valid_mask, rank_from_newest)
