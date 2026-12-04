import numpy as np
import torch
from torch import nn
from models.CRAFT import CRAFT
from models.modules import MLP


class CRAFTV15(CRAFT):
    """
    CRAFTV15: CRAFT with a risk-set (exposure) channel for the candidate.

    Problem. CRAFT scores a candidate from the source's recent choices, the candidate's identity and the time since the
    candidate's last link. It never sees what else was available when the source made those choices, so it cannot tell
    "the source never met d" from "d was live every time the source chose and the source passed it over".

    Risk set (relational event models, Butts 2008). A node d is at risk at time s if it has linked before s and its
    last link before s is at most w old (w is a per-dataset quantile of the gaps between a node's consecutive links).
    From the event stream strictly before the prediction time t, for each (source u, candidate d):

        E(u, d)  = number of the source's history events i (CRAFT's own window) at which d was at risk or chosen
        C(u, d)  = number of those events at which d was chosen (CRAFT's repeat count)
        X(d, t)  = number of system events during which d was at risk before t           (d's exposure)
        H(d, t)  = number of links of d before t                                           (d's hits)
        p(d, t)  = (H + 1) / (X + 1 / p0)          hit rate of d when at risk, one pseudo-hit at the global rate p0
        r(u, d)  = (C + p) / (E + 1)               the source's hit rate on d when exposed, backed off to p

    The channel feeds [log1p(E), log r, log p] into CRAFT's output MLP next to the attention readout and CRAFT's own
    candidate features. The scalars are standardised by a non-affine BatchNorm and encoded by a one-layer MLP without
    the LayerNorm CRAFT puts on its scalars, so their magnitude survives.

    Control (--risk_features popularity). The same channel with the same width carries raw popularity and age
    instead of exposure-normalised rates: [log1p(H), log1p(links of d in [t - w, t)), log1p(age of d / w)]. If the
    exposure version does not beat this control, the exposure signal is popularity in disguise.

    Nested test (--risk_features both). The popularity scalars and the exposure scalars together, through the same
    channel width; it differs from the control only by the three exposure inputs, so it measures what exposure adds
    beyond popularity. (On uci, seed 0, exposure alone lost to the control by about 1.6 MRR at both windows.)

    Training is CRAFT's unchanged: the same negatives, BPR loss and per-dataset hyperparameters. All lookups read links
    strictly before the prediction time from a sorted event index on the device.
    """

    def __init__(self, *args, risk_features='exposure', **kwargs):
        """
        :param risk_features: str, 'exposure' (the risk-set rates), 'popularity' (the control of the same width) or
            'both' (popularity and exposure scalars, the nested test)
        (the other parameters are CRAFT's)
        """
        super(CRAFTV15, self).__init__(*args, **kwargs)
        assert risk_features in ['exposure', 'popularity', 'both']
        self.risk_features = risk_features
        self.num_risk_features = 6 if risk_features == 'both' else 3
        self.risk_norm = nn.BatchNorm1d(self.num_risk_features, affine=False)
        self.risk_projection = MLP(num_layers=1, input_dim=self.num_risk_features, hidden_dim=self.hidden_size,
                                   output_dim=self.hidden_size, dropout=self.hidden_dropout_prob, use_act=True)
        # CRAFT's output MLP, widened by the risk channel
        old = self.output_layer
        num_output_layer = len(old.lins) if hasattr(old, 'lins') else 1
        output_dim = old.lins[0].in_features + self.hidden_size
        self.output_layer = MLP(num_layers=num_output_layer, input_dim=output_dim, hidden_dim=output_dim, output_dim=1,
                                dropout=self.hidden_dropout_prob, use_act=True,
                                skip_connection=getattr(old, 'skip_connection', False))
        self.risk_projection.apply(self._init_weights)
        self.output_layer.apply(self._init_weights)
        self.risk_index = None

    def set_risk_index(self, train_data, full_data, window_quantile=0.5, logger=None):
        """
        index every node's links by (node, time), the global event times, and each link's contribution to its node's
        exposure; the window and the global rate p0 come from the training edges only
        :param train_data: Data, the training edges
        :param full_data: Data, all edges (only links strictly before a prediction time are ever read)
        :param window_quantile: float, w is this quantile of the gaps between a node's consecutive training links
        """
        def node_events(data):
            nodes = np.concatenate([data.src_node_ids, data.dst_node_ids]).astype(np.int64)
            times = np.concatenate([data.node_interact_times, data.node_interact_times]).astype(np.float64)
            order = np.lexsort((times, nodes))
            return nodes[order], times[order]

        # ---- the risk window, from the training edges ----
        train_nodes, train_times = node_events(train_data)
        same_node = train_nodes[1:] == train_nodes[:-1]
        gaps = (train_times[1:] - train_times[:-1])[same_node]
        gaps = gaps[gaps > 0]
        window = float(np.quantile(gaps, window_quantile)) if gaps.size else 1.0

        # ---- exposure of each link: system events in (a_j, min(a_j + w, a_next)] ----
        def exposure_segments(nodes, times, global_times):
            next_time = np.where(np.r_[nodes[1:] == nodes[:-1], False], np.r_[times[1:], np.inf], np.inf)
            end = np.minimum(times + window, next_time)
            return np.searchsorted(global_times, end, side='right') - np.searchsorted(global_times, times, side='right')

        train_global = np.sort(np.asarray(train_data.node_interact_times, dtype=np.float64))
        train_exposure = exposure_segments(train_nodes, train_times, train_global).sum()
        prior_rate = float(len(train_nodes)) / max(float(train_exposure), 1.0)

        nodes, times = node_events(full_data)
        global_times = np.sort(np.asarray(full_data.node_interact_times, dtype=np.float64))
        segments = exposure_segments(nodes, times, global_times).astype(np.int64)
        prefix = np.concatenate([[0], np.cumsum(segments)]).astype(np.int64)
        unique_keys = np.unique(nodes)
        unique_times = np.unique(times)
        codes = np.searchsorted(unique_keys, nodes).astype(np.int64) * (len(unique_times) + 1) + \
            np.searchsorted(unique_times, times).astype(np.int64)
        to_device = lambda array: torch.from_numpy(np.ascontiguousarray(array)).to(self.device)
        self.risk_index = {'keys': to_device(unique_keys), 'codes': to_device(codes), 'unique_times': to_device(unique_times),
                           'times': to_device(times), 'prefix': to_device(prefix), 'global_times': to_device(global_times)}
        self.risk_window = window
        self.prior_rate = prior_rate
        if logger is not None:
            logger.info(f'CRAFTV15 ({self.risk_features}): risk window w = {window:.4g} (quantile {window_quantile} of '
                        f'link gaps), global hit rate when at risk p0 = {prior_rate:.4g} '
                        f'(about {1.0 / prior_rate:.1f} of {len(unique_keys)} nodes at risk per event)')

    def _range_before(self, nodes, query_times):
        """
        positions [lo, hi) in the index of the links of each node strictly before each time
        :param nodes: Tensor of int64, any shape
        :param query_times: Tensor of float64, same shape
        """
        index = self.risk_index
        keys, codes, unique_times = index['keys'], index['codes'], index['unique_times']
        num_ranks = unique_times.numel() + 1
        key_idx = torch.searchsorted(keys, nodes.contiguous()).clamp(max=keys.numel() - 1)
        found = keys[key_idx] == nodes
        time_rank = torch.searchsorted(unique_times, query_times.contiguous())
        lo = torch.searchsorted(codes, (key_idx * num_ranks).contiguous())
        hi = torch.searchsorted(codes, (key_idx * num_ranks + time_rank).contiguous())
        return lo, torch.where(found, hi, lo)

    def risk_scalars(self, raw_test_dst, test_dst, src_neighb_seq, neighbors_interact_times, cur_times):
        """
        the three risk-channel scalars of every candidate
        :param raw_test_dst: Tensor, shape (batch_size, num_candidates), raw ids
        :param test_dst: Tensor, same shape, ids in CRAFT's candidate space
        :param src_neighb_seq: Tensor, shape (batch_size, max_seq_length), ids in CRAFT's candidate space, 0 = padding
        :param neighbors_interact_times: Tensor, shape (batch_size, max_seq_length)
        :param cur_times: Tensor, shape (batch_size, )
        :return: Tensor, shape (batch_size, num_candidates, num_risk_features)
        """
        index = self.risk_index
        times, window = index['times'], self.risk_window
        nodes = raw_test_dst.long()
        now = cur_times.double().view(-1, 1).expand_as(nodes)
        lo, hi = self._range_before(nodes, now)
        hits = (hi - lo).double()
        has_link = hi > lo
        last = torch.where(has_link, times[(hi - 1).clamp(min=0)], now)

        scalars = []
        if self.risk_features in ['popularity', 'both']:
            _, hi_recent = self._range_before(nodes, now - window)
            recent = (hi - torch.maximum(hi_recent, lo)).double()
            first = torch.where(has_link, times[lo.clamp(max=times.numel() - 1)], now)
            age = (now - first).clamp(min=0.0) / window
            scalars += [torch.log1p(hits), torch.log1p(recent), torch.log1p(age)]
            if self.risk_features == 'popularity':
                return torch.stack(scalars, dim=-1).float()

        # ---- exposure of d before t: complete segments of its earlier links plus the open one of its last link ----
        global_times, prefix = index['global_times'], index['prefix']
        complete = torch.where(hi - 1 > lo, prefix[(hi - 1).clamp(min=0)] - prefix[lo], torch.zeros_like(lo))
        open_end = torch.minimum(torch.searchsorted(global_times, (last + window).contiguous(), right=True),
                                 torch.searchsorted(global_times, now.contiguous()))
        open_part = (open_end - torch.searchsorted(global_times, last.contiguous(), right=True)).clamp(min=0)
        exposure = (complete + open_part * has_link.long()).double()
        rate = (hits + 1.0) / (exposure + 1.0 / self.prior_rate)

        # ---- the source's exposure to d: its history events at which d was at risk or chosen ----
        batch_size, num_candidates = nodes.shape
        max_seq_length = src_neighb_seq.shape[1]
        valid = (src_neighb_seq != 0).view(batch_size, 1, max_seq_length)
        event_times = neighbors_interact_times.double().view(batch_size, 1, max_seq_length).expand(batch_size, num_candidates, max_seq_length)
        lo_i, hi_i = self._range_before(nodes.unsqueeze(-1).expand_as(event_times), event_times)
        at_risk = (hi_i > lo_i) & (event_times - times[(hi_i - 1).clamp(min=0)] <= window)
        chosen = test_dst.view(batch_size, num_candidates, 1) == src_neighb_seq.view(batch_size, 1, max_seq_length)
        exposed = ((at_risk | chosen) & valid).sum(-1).double()
        chosen = (chosen & valid).sum(-1).double()
        pair_rate = (chosen + rate) / (exposed + 1.0)
        scalars += [torch.log1p(exposed), torch.log(pair_rate), torch.log(rate)]
        return torch.stack(scalars, dim=-1).float()

    def forward(self, src_neighb_seq, src_neighb_seq_len, neighbors_interact_times, cur_times, test_dst=None,
                dst_last_update_times=None):
        """
        CRAFT's forward with the risk channel concatenated before the output MLP; ids are in CRAFT's candidate space
        """
        bs = src_neighb_seq.shape[0]
        src_neighb_seq_len[src_neighb_seq_len == 0] = 1
        neighb_emb = self.node_embedding(src_neighb_seq)
        if self.output_cat_time_intervals:
            dst_last_update_intervals = cur_times.view(-1, 1) - dst_last_update_times
            dst_last_update_intervals[dst_last_update_times < -1] = -100000
            dst_last_update_intervals = dst_last_update_intervals.to(self.device)
            dst_node_time_intervals_feat = self.time_projection(dst_last_update_intervals.float().view(-1, 1)).view(dst_last_update_intervals.shape[0], dst_last_update_intervals.shape[1], -1)
            dst_node_time_intervals_feat = self.LayerNorm_time_intervals(dst_node_time_intervals_feat)
            dst_node_time_intervals_feat = self.dropout(dst_node_time_intervals_feat)
        test_dst_emb = self.node_embedding(test_dst)
        test_dst_emb = self.LayerNorm(test_dst_emb.view(bs, -1, self.hidden_size))
        test_dst_emb = self.emb_dropout(test_dst_emb)
        if self.output_cat_repeat_times:
            repeat_times = test_dst.view(bs, test_dst.shape[1], 1) == src_neighb_seq.view(bs, 1, src_neighb_seq.shape[1])
            repeat_times = repeat_times.sum(dim=-1).unsqueeze(-1).float()
            repeat_times_feat = self.repeat_times_projection(repeat_times.float()).view(bs, -1, self.hidden_size)
            repeat_times_feat = self.LayerNorm_repeat_times(repeat_times_feat)
            repeat_times_feat = self.dropout(repeat_times_feat)
        if self.use_pos:
            position_ids = torch.arange(src_neighb_seq.size(1), dtype=torch.long, device=src_neighb_seq.device)
            position_ids = position_ids.unsqueeze(0).expand_as(src_neighb_seq)
            input_emb = neighb_emb + self.position_embedding(position_ids)
        else:
            input_emb = neighb_emb
        input_emb = self.LayerNorm(input_emb)
        input_emb = self.emb_dropout(input_emb)
        if self.input_cat_time_intervals:
            src_neighbor_interact_time_intervals = cur_times.view(-1, 1) - neighbors_interact_times
            src_neighbor_interact_time_intervals[src_neighb_seq == 0] = -100000
            src_neighb_time_embedding = self.time_projection(src_neighbor_interact_time_intervals.to(self.device).float().view(-1, 1)).view(src_neighb_seq.shape[0], src_neighb_seq.shape[1], -1)
            src_neighb_time_embedding = self.LayerNorm_time_intervals(src_neighb_time_embedding)
            src_neighb_time_embedding = self.dropout(src_neighb_time_embedding)
            input_emb = torch.cat([input_emb, src_neighb_time_embedding], dim=-1)

        attention_mask = src_neighb_seq != 0
        test_dst_mask = torch.ones(test_dst_emb.shape[0], test_dst_emb.shape[1]).to(self.device)
        extended_attention_mask = self.get_attention_mask(test_dst_mask, mask_b=attention_mask)
        output = self.cross_attention(test_dst_emb, extended_attention_mask, input_emb, output_all_encoded_layers=True)[-1]
        if self.output_cat_time_intervals:
            output = torch.cat([output, dst_node_time_intervals_feat], dim=-1).float()
        if self.output_cat_repeat_times:
            output = torch.cat([output, repeat_times_feat], dim=-1).float()

        # ---- risk channel ----
        raw_test_dst = test_dst + self.dst_min_idx - 1
        scalars = self.risk_scalars(raw_test_dst, test_dst, src_neighb_seq, neighbors_interact_times, cur_times)
        scalars = self.risk_norm(scalars.view(-1, self.num_risk_features))
        risk_feat = self.risk_projection(scalars).view(bs, test_dst.shape[1], self.hidden_size)
        output = torch.cat([output, risk_feat], dim=-1)

        output = self.output_layer(output.view(-1, output.shape[-1])).view(output.shape[0], output.shape[1], -1)
        return output
