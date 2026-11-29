import numpy as np
import torch
from models.CRAFTV12 import CRAFTV12


class CRAFTV13(CRAFTV12):
    """
    CRAFTV13: CRAFTV12 (CRAFTV9 + test-time identity fold-in) with a test-time region-switch prior.

    Problem (regime dilution). A source's next destination depends on the regime it is in now, and sources switch
    regimes abruptly: on GoogleLocal a user who reviews places in another city keeps reviewing places there. CRAFT-style
    models score a candidate against the whole history window (attention or decayed sums), so after a switch the old
    regime, which fills most of the window, outvotes the new one. On GoogleLocal 26% of test queries come from sources
    whose most recent destination lies outside their usual community, and CRAFTV12 scores 0.54 MRR on them against 0.67
    overall. The finer signal (item-to-item transitions from the last destination) is too sparse to help there (+0.1).

    Solution (coarse-grained current context, from region-level transitions in next-POI recommendation). Communities
    are fitted once on the training graph (Louvain). At prediction time the source's current context is the community
    of its most recent neighbour, and a candidate in that community gets a bonus:

        logit(s, c, t) = CRAFTV12 logit + w * 1[comm(c) == comm(last neighbour of s before t)]

    The weight w (in logit units, so it means the same with one negative per positive in validation and with many in
    the test ranking) is not trained. Communities fitted on the training graph contain the training edges themselves, so the
    indicator is inflated on training queries (on GoogleLocal 81% of training positives sit in the current community
    against 71% of test positives) and a learned weight would over-trust it. Training and early stopping are therefore
    exactly CRAFTV12's (w = 0); after training w is picked from a small grid by validation average precision and then
    applied at test. w is a plain attribute, not a state-dict entry, so reloading the checkpoint does not reset it.
    """

    def __init__(self, *args, **kwargs):
        super(CRAFTV13, self).__init__(*args, **kwargs)
        self.region_weight = 0.0
        self.node_community = None

    def set_region_index(self, train_data, seed=0, logger=None):
        """
        Louvain communities of the (undirected) training graph; nodes absent from it get -1 and never match
        :param train_data: Data, the training edges
        """
        src = np.asarray(train_data.src_node_ids, dtype=np.int64)
        dst = np.asarray(train_data.dst_node_ids, dtype=np.int64)
        num_nodes = int(max(src.max(), dst.max())) + 1
        try:
            # igraph's C implementation is much faster on large graphs (pip install python-igraph)
            import igraph
            nodes, inverse = np.unique(np.concatenate([src, dst]), return_inverse=True)
            graph = igraph.Graph(n=len(nodes), edges=inverse.reshape(2, -1).T.tolist(), directed=False).simplify()
            membership = np.asarray(graph.community_multilevel().membership, dtype=np.int64)
            community = np.full(num_nodes, -1, dtype=np.int64)
            community[nodes] = membership
        except ImportError:
            import networkx as nx
            graph = nx.Graph()
            graph.add_edges_from(zip(src.tolist(), dst.tolist()))
            community = np.full(num_nodes, -1, dtype=np.int64)
            for label, members in enumerate(nx.community.louvain_communities(graph, seed=seed)):
                community[list(members)] = label
        if logger is not None:
            logger.info(f'region prior: {community.max() + 1} communities on the training graph')
        self.node_community = torch.from_numpy(community).to(self.device)

    def _community_of(self, raw_ids):
        known = (raw_ids >= 0) & (raw_ids < self.node_community.numel())
        return torch.where(known, self.node_community[raw_ids.clamp(min=0, max=self.node_community.numel() - 1)],
                           torch.full_like(raw_ids, -1))

    def forward(self, src_neighb_seq, src_neighb_seq_len, neighbors_interact_times, cur_times, test_dst,
                dst_last_update_times):
        """
        CRAFTV12's logits; in evaluation, plus the region-switch bonus (see the class docstring)
        """
        logits = super(CRAFTV13, self).forward(src_neighb_seq, src_neighb_seq_len, neighbors_interact_times,
                                               cur_times, test_dst, dst_last_update_times)
        if self.training or self.node_community is None or self.region_weight == 0.0:
            return logits
        # the history window is left-aligned (padding on the right), so the most recent neighbour is the last valid one
        neighbours = src_neighb_seq.long()
        valid = (neighbours - self.dst_min_idx + 1) > 0
        last_position = (valid.long().sum(dim=-1) - 1).clamp(min=0)
        last_neighbour = neighbours.gather(1, last_position.unsqueeze(-1)).squeeze(-1)
        current = torch.where(valid.any(dim=-1), self._community_of(last_neighbour), torch.full_like(last_neighbour, -1))
        candidate_community = self._community_of(test_dst.long())
        in_current = ((candidate_community == current.unsqueeze(-1)) & (current.unsqueeze(-1) >= 0)).float()
        return logits + self.region_weight * in_current
