import math
import torch
from torch import nn
from models.CRAFTV12 import CRAFTV12
from models.modules import MLP


class CRAFTV14(CRAFTV12):
    """
    CRAFTV14: CRAFTV12 with a live-audience channel for the candidate.

    Problem (asymmetric liveness). Since the move from node memory to recent neighbours, CTDG link predictors represent
    the SOURCE live, by its recent interactions, but the CANDIDATE by a learned ID embedding. The ID is fitted on the
    training split and frozen, and it is only as good as the number of training links of that candidate. The source side
    of the score is current; the candidate side describes who the candidate used to be.

    Solution (the recent-neighbour principle applied to the candidate, as live user-based collaborative filtering in the
    model's own latent space). A candidate is also represented by its current audience: the m most recent nodes that
    linked to it before t, each summarised by its own L most recent history items in the projected space in which the
    source's history is matched:

        q(u, t_u) = mean_i P(LN(e(i)))  over the L most recent history items i of u before t_u
        a(d, t)   = mean of q(u_j, t_j) over the m most recent neighbours u_j of d before t

    The source's history is matched against a(d, t) with the same decayed pairwise affinity as against the ID, and those
    affinities (plus whether the candidate has an audience and its size) are extra scorer inputs. The channel is used in
    training and evaluation alike and only reads links strictly before the prediction time, so training is CRAFT's
    protocol unchanged (same negatives, loss and per-dataset hyperparameters). Test-time fold-in of the ID (CRAFTV12) is
    kept.

    Identity dropout (--id_dropout p). In training every candidate's identity has been fitted to its links, so the audience
    looks redundant and the scorer learns to ignore it (on uci, without dropout, the trained channel added nothing). With
    probability p a training candidate's identity is replaced by its audience vector, as a stale identity would be at
    test time, so the scorer learns to rely on the audience when the identity is uninformative.
    """

    def __init__(self, *args, **kwargs):
        super(CRAFTV14, self).__init__(*args, **kwargs)
        # share of training candidates whose identity is replaced by their audience (set from --id_dropout)
        self.id_dropout = 0.0
        # decayed affinities per kernel and the strongest one against the audience, whether there is one, its log size
        audience_dim = self.num_latent_kernels + 1 + 2
        base_dim = self.output_layer.lins[0].in_features if hasattr(self.output_layer, 'lins') else None
        scorer_dim = (self.num_latent_kernels + 3 + (2 if self.output_cat_time_intervals else 0)
                      + (1 if self.output_cat_repeat_times else 0) + audience_dim)
        assert base_dim is None or base_dim == scorer_dim - audience_dim
        num_output_layer = len(self.output_layer.lins) if hasattr(self.output_layer, 'lins') else 2
        self.output_layer = MLP(num_layers=num_output_layer, input_dim=scorer_dim, hidden_dim=self.hidden_size,
                                output_dim=1, dropout=self.hidden_dropout_prob, use_act=True, skip_connection=False)
        self.output_layer.apply(self._init_weights)

    def audience(self, raw_test_dst, cur_times):
        """
        the live audience vector of each candidate (projected space, rescaled to the norm of a LayerNorm output)
        :return: audience (batch_size, num_candidates, F), has_audience (batch_size, num_candidates), size (same)
        """
        index = self.foldin_index
        nodes = raw_test_dst.long()
        query_times = cur_times.double().view(-1, 1).expand_as(nodes)
        lo, hi = self._range_before(nodes, query_times)
        positions, linker_valid = self._recent(lo, hi, self.foldin_neighbors)
        linkers, linker_times = index['neighbours'][positions], index['times'][positions]
        lo_u, hi_u = self._range_before(linkers, linker_times)
        item_positions, item_valid = self._recent(lo_u, hi_u, self.foldin_history)
        items = index['neighbours'][item_positions]
        items = (items - self.dst_min_idx + 1).masked_fill(items - self.dst_min_idx + 1 < 0, 0)
        item_valid = item_valid & (items != 0) & linker_valid.unsqueeze(-1)
        projected = self.history_projection(self.emb_dropout(self.LayerNorm(self.node_embedding(items * item_valid.long()))))
        weights = item_valid.float()
        query = (projected * weights.unsqueeze(-1)).sum(-2) / weights.sum(-1, keepdim=True).clamp(min=1.0)
        has_query = item_valid.any(-1)
        audience = (query * has_query.unsqueeze(-1).float()).sum(-2) / has_query.sum(-1, keepdim=True).clamp(min=1).float()
        has_audience = has_query.any(-1)
        audience = nn.functional.normalize(audience, dim=-1) * math.sqrt(self.hidden_size) * has_audience.unsqueeze(-1).float()
        return audience, has_audience.float(), has_query.sum(-1).float()

    def forward(self, src_neighb_seq, src_neighb_seq_len, neighbors_interact_times, cur_times, test_dst,
                dst_last_update_times):
        batch_size, max_seq_length = src_neighb_seq.shape
        num_candidates = test_dst.shape[1]
        raw_test_dst = test_dst

        # ---- reindex into the candidate id space, as CRAFT does ----
        src_neighb_seq = (src_neighb_seq - self.dst_min_idx + 1).masked_fill(src_neighb_seq - self.dst_min_idx + 1 < 0, 0)
        test_dst = test_dst - self.dst_min_idx + 1
        valid_mask = src_neighb_seq != 0
        src_elapsed = (cur_times.float().view(-1, 1) - neighbors_interact_times.float()).clamp(min=0.0) * valid_mask.float()
        time_scale = self._get_time_scale(src_elapsed, valid_mask)
        normalized_elapsed = src_elapsed / time_scale
        candidate_matches = (test_dst.view(batch_size, num_candidates, 1) ==
                             src_neighb_seq.view(batch_size, 1, max_seq_length)) & valid_mask.view(batch_size, 1, max_seq_length)

        # ---- live audience of each candidate ----
        audience, has_audience, audience_size = self.audience(raw_test_dst, cur_times)

        # ---- candidate identity (folded in at test time, as in CRAFTV12) ----
        static_emb = self.emb_dropout(self.LayerNorm(self.node_embedding(test_dst)))
        if self.training:
            candidate_emb = static_emb
            if self.id_dropout > 0:
                # identity dropout: no identity is stale in training, so without this the scorer learns to ignore the
                # audience; hiding a share of identities behind their audience teaches it to rely on the audience
                hide = ((torch.rand(has_audience.shape, device=has_audience.device) < self.id_dropout) & (has_audience > 0)).float().unsqueeze(-1)
                candidate_emb = (1.0 - hide) * static_emb + hide * audience
        else:
            folded, rho = self.folded_identity(raw_test_dst, cur_times, static_emb)
            rho = rho * (~candidate_matches.any(dim=-1)).float()
            candidate_emb = (1.0 - rho).unsqueeze(-1) * static_emb + rho.unsqueeze(-1) * folded

        history_emb = self.history_projection(self.emb_dropout(self.LayerNorm(self.node_embedding(src_neighb_seq))))
        features = [self.latent_affinity(history_emb, candidate_emb, valid_mask, normalized_elapsed)]

        # ---- live audience channel ----
        audience_affinity = self.latent_affinity(history_emb, audience, valid_mask, normalized_elapsed)[..., :self.num_latent_kernels + 1]
        features += [audience_affinity * has_audience.unsqueeze(-1), has_audience.unsqueeze(-1), torch.log1p(audience_size).unsqueeze(-1)]

        # ---- CRAFT's candidate features, as log-scaled scalars ----
        if self.output_cat_time_intervals:
            never = (dst_last_update_times < -1).float()
            since_last = ((cur_times.view(-1, 1) - dst_last_update_times).float().clamp(min=0.0) / time_scale) * (1.0 - never)
            features += [torch.log1p(since_last).unsqueeze(-1), never.unsqueeze(-1)]
        if self.output_cat_repeat_times:
            features.append(torch.log1p(candidate_matches.sum(dim=-1, keepdim=True).float()))

        scorer_input = torch.cat(features, dim=-1)
        logits = self.output_layer(scorer_input.view(-1, scorer_input.shape[-1])).view(batch_size, num_candidates)
        return logits + self.node_bias(test_dst).squeeze(-1)
