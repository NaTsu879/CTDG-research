import math
import torch
from torch import nn
from models.modules import BPRLoss, MLP


class CRAFTV16(torch.nn.Module):
    """
    CRAFTV16: a diffusing interest mixture (no candidate-aware attention).

    What candidate-aware matching does. CRAFT lets each candidate d query the source's history: softmax(<q(d), k(h_i)>)
    picks the history items that look like d, their values are averaged, and an MLP scores the average. It is item-based
    collaborative filtering with a learned similarity: "does d resemble something the source did?". Two things are
    outside it. (1) The candidate decides what to read, and the softmax renormalises over the history, so how much of the
    history supports d (several events, or one) is not kept. (2) Every past event has the same reach whatever its age:
    time only re-weights events (position embeddings), it never changes how precisely an event pins down the next
    destination.

    Mechanism. The source's history defines a probability distribution over the embedding space of where it goes next.
    Each past event i (item h_i, elapsed time dt_i) is a Gaussian anchor whose spread grows with elapsed time, as
    interest diffuses away from where it was observed:

        mu_i          = x(h_i) + T x(h_i)                      x = LN(e), T a learned drift (starts at 0)
        sigma_i^2     = s0 + D phi(dt_i),                      phi(dt) = log(1 + dt / tau)     (D >= 0: diffusion)
        log pi_i      = log_softmax_i w(phi(dt_i))             mixture weights from elapsed time only, not from d
        l_i(d)        = -gamma [ ||x(d) - mu_i||^2 / (2 F sigma_i^2) + log(sigma_i^2) / 2 ]
        mix(d)        = logsumexp_i ( log pi_i + l_i(d) )

    plus a background component for candidates no anchor supports, the candidate's base rate from its own recent
    activity (CRAFTV10's magnitude-preserving multiscale recency) and a learned per-candidate bias:

        s(d) = logaddexp( log rho + b_d + g(recency of d),  log(1 - rho) + mix(d) )

    s is the log-intensity of a spatio-temporal Hawkes process whose triggering kernel lives in the embedding space and
    is non-separable: a recent event predicts a sharp peak (a repeat of the same item), an old event predicts a broad
    neighbourhood (exploration near it), and each event carries unit mass, so k events at d add log k (the repeat count
    is not a feature, it falls out of the mixture). The candidate never chooses what to read: the mixture is the same for
    every candidate, only evaluated at a different point.

    Special cases. D = 0 and constant pi: a kernel density over the history (time-decayed HTNE-style excitation). D -> inf
    or rho -> 1: popularity and recency only.

    Training is CRAFT's: the same negatives, BPR loss and per-dataset hyperparameters (num_layers, num_heads, use_pos
    are not used). Cost per batch: B q k F for the distances.
    """

    def __init__(self, n_heads, hidden_size, hidden_dropout_prob, attn_dropout_prob, layer_norm_eps, initializer_range,
                 n_nodes, max_seq_length, device, loss_type, use_pos=True, output_cat_time_intervals=True,
                 output_cat_repeat_times=True, num_output_layer=2, emb_dropout_prob=0.1, diffusion=True,
                 scalar_scales=(0.01, 0.1, 1.0, 10.0, 100.0), time_scale_momentum=0.99):
        """
        the arguments up to emb_dropout_prob follow CRAFTV9's constructor (n_heads, attn_dropout_prob, use_pos and
        output_cat_repeat_times are not used: there is no attention, and repeats are counted by the mixture)
        :param diffusion: bool, whether an anchor's spread grows with elapsed time (False is the ablation: fixed spread)
        :param scalar_scales: tuple of float, scales of the candidate's multiscale recency, as multiples of tau
        :param time_scale_momentum: float, momentum of tau, the running median of the history's elapsed times
        """
        super(CRAFTV16, self).__init__()
        self.hidden_size = hidden_size
        self.layer_norm_eps = layer_norm_eps
        self.initializer_range = initializer_range
        self.n_nodes = n_nodes
        self.max_seq_length = max_seq_length
        self.output_cat_time_intervals = output_cat_time_intervals
        self.diffusion = diffusion
        self.time_scale_momentum = time_scale_momentum
        self.eps = 1e-6
        self.device = device

        # ---- anchors ----
        self.node_embedding = nn.Embedding(self.n_nodes + 1, self.hidden_size, padding_idx=0)
        self.LayerNorm = nn.LayerNorm(self.hidden_size, eps=self.layer_norm_eps)
        self.emb_dropout = nn.Dropout(emb_dropout_prob)
        self.drift = nn.Linear(self.hidden_size, self.hidden_size)
        # spread: sigma^2 = exp(log_s0) + exp(log_D) phi(dt); concentration gamma = exp(log_gamma)
        self.log_s0 = nn.Parameter(torch.tensor(math.log(0.1)))
        self.log_D = nn.Parameter(torch.tensor(math.log(0.1)))
        self.log_gamma = nn.Parameter(torch.tensor(math.log(10.0)))
        # mixture weights from elapsed time only
        self.weight_net = MLP(num_layers=2, input_dim=1, hidden_dim=16, output_dim=1, dropout=0.0, use_act=True,
                              skip_connection=False)

        # ---- background: the candidate's base rate ----
        self.node_bias = nn.Embedding(self.n_nodes + 1, 1, padding_idx=0)
        self.register_buffer('scalar_scales', torch.tensor(scalar_scales, dtype=torch.float))
        background_dim = len(scalar_scales) + 1 if self.output_cat_time_intervals else 1
        self.background_net = MLP(num_layers=2, input_dim=background_dim, hidden_dim=self.hidden_size, output_dim=1,
                                  dropout=hidden_dropout_prob, use_act=True, skip_connection=False)
        self.background_logit = nn.Parameter(torch.tensor(-2.0))

        self.register_buffer('time_scale', torch.ones(1))
        self.register_buffer('time_scale_initialized', torch.zeros(1))

        self.loss_type = loss_type
        if self.loss_type == 'BCE':
            self.loss_fct = nn.BCELoss()
        elif self.loss_type == 'BPR':
            self.loss_fct = BPRLoss()
        else:
            self.loss_fct = nn.CrossEntropyLoss()
        self.apply(self._init_weights)
        with torch.no_grad():
            # start with no drift and no preference between candidates
            self.drift.weight.zero_()
            self.drift.bias.zero_()
            self.node_bias.weight.zero_()

    def set_min_idx(self, src_min_idx, dst_min_idx):
        self.src_min_idx = src_min_idx
        self.dst_min_idx = dst_min_idx

    def _init_weights(self, module):
        if isinstance(module, (nn.Embedding, nn.Linear)):
            module.weight.data.normal_(mean=0.0, std=self.initializer_range)
        elif isinstance(module, nn.LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)
        if isinstance(module, nn.Linear) and module.bias is not None:
            module.bias.data.zero_()

    def _get_time_scale(self, elapsed_times: torch.Tensor, valid_mask: torch.Tensor):
        """
        running median of the history's elapsed times, updated during training only, without host synchronisation
        """
        if self.training:
            with torch.no_grad():
                batch_scale = torch.nanmedian(elapsed_times.masked_fill(~valid_mask, float('nan'))).clamp(min=self.eps).view(1)
                updated = torch.where(self.time_scale_initialized > 0,
                                      self.time_scale_momentum * self.time_scale + (1.0 - self.time_scale_momentum) * batch_scale,
                                      batch_scale)
                has_valid = ~torch.isnan(batch_scale)
                self.time_scale.copy_(torch.where(has_valid, updated, self.time_scale))
                self.time_scale_initialized.copy_(torch.where(has_valid, torch.ones_like(self.time_scale_initialized),
                                                              self.time_scale_initialized))
        return self.time_scale.clamp(min=self.eps)

    def forward(self, src_neighb_seq, src_neighb_seq_len, neighbors_interact_times, cur_times, test_dst,
                dst_last_update_times):
        """
        log-intensity of every candidate, node ids are raw ids and every tensor is on self.device
        :param src_neighb_seq: Tensor, shape (batch_size, max_seq_length), the source's recent history
        :param neighbors_interact_times: Tensor, shape (batch_size, max_seq_length)
        :param cur_times: Tensor, shape (batch_size, ), prediction times
        :param test_dst: Tensor, shape (batch_size, num_candidates), column 0 is the positive candidate
        :param dst_last_update_times: Tensor, shape (batch_size, num_candidates), -100000 when unknown
        :return: Tensor, shape (batch_size, num_candidates)
        """
        # ---- reindex into the candidate id space, as CRAFT does ----
        src_neighb_seq = (src_neighb_seq - self.dst_min_idx + 1).masked_fill(src_neighb_seq - self.dst_min_idx + 1 < 0, 0)
        test_dst = test_dst - self.dst_min_idx + 1
        valid_mask = src_neighb_seq != 0
        elapsed = (cur_times.float().view(-1, 1) - neighbors_interact_times.float()).clamp(min=0.0) * valid_mask.float()
        tau = self._get_time_scale(elapsed, valid_mask)
        phi = torch.log1p(elapsed / tau)

        # ---- anchors: drifted position, spread growing with elapsed time ----
        history = self.emb_dropout(self.LayerNorm(self.node_embedding(src_neighb_seq)))
        anchors = history + self.drift(history)
        candidates = self.emb_dropout(self.LayerNorm(self.node_embedding(test_dst)))
        spread = self.log_s0.exp() + (self.log_D.exp() * phi if self.diffusion else 0.0 * phi)
        # squared distances per (candidate, anchor), averaged over dimensions
        sq_dist = (candidates.pow(2).sum(-1, keepdim=True) - 2.0 * torch.einsum('bcf,blf->bcl', candidates, anchors)
                   + anchors.pow(2).sum(-1).unsqueeze(1)).clamp(min=0.0) / self.hidden_size
        spread = spread.unsqueeze(1)
        log_density = -self.log_gamma.exp() * (sq_dist / (2.0 * spread) + 0.5 * torch.log(spread))
        # mixture weights from elapsed time only: the same for every candidate
        log_weights = self.weight_net(phi.unsqueeze(-1)).squeeze(-1).masked_fill(~valid_mask, -1e4)
        log_weights = torch.log_softmax(log_weights, dim=-1).unsqueeze(1)
        has_history = valid_mask.any(dim=1, keepdim=True)
        mixture = torch.logsumexp((log_weights + log_density).masked_fill(~valid_mask.unsqueeze(1), -1e4), dim=-1)
        mixture = mixture.masked_fill(~has_history, -1e4)

        # ---- background: the candidate's base rate from its own recent activity ----
        if self.output_cat_time_intervals:
            never = (dst_last_update_times < -1).float()
            since_last = ((cur_times.view(-1, 1) - dst_last_update_times).float().clamp(min=0.0) / tau) * (1.0 - never)
            recency = torch.log1p(since_last.unsqueeze(-1) / self.scalar_scales) * (1.0 - never).unsqueeze(-1)
            background_input = torch.cat([recency, never.unsqueeze(-1)], dim=-1)
        else:
            background_input = torch.zeros(test_dst.shape + (1,), device=test_dst.device)
        background = self.background_net(background_input.view(-1, background_input.shape[-1])).view(test_dst.shape)
        background = background + self.node_bias(test_dst).squeeze(-1)

        rho = torch.sigmoid(self.background_logit)
        return torch.logaddexp(torch.log(rho) + background, torch.log1p(-rho) + mixture)

    def compute_scores(self, src_neighb_seq, src_neighb_seq_len, src_neighb_interact_times, cur_pred_times, test_dst,
                       dst_last_update_times):
        return self.forward(src_neighb_seq=src_neighb_seq.to(self.device),
                            src_neighb_seq_len=src_neighb_seq_len.to(self.device),
                            neighbors_interact_times=src_neighb_interact_times.to(self.device),
                            cur_times=cur_pred_times.to(self.device),
                            test_dst=test_dst.to(self.device),
                            dst_last_update_times=dst_last_update_times.to(self.device))

    def predict(self, src_neighb_seq, src_neighb_seq_len, src_neighb_interact_times, cur_pred_times, test_dst,
                dst_last_update_times):
        logits = self.compute_scores(src_neighb_seq, src_neighb_seq_len, src_neighb_interact_times, cur_pred_times,
                                     test_dst, dst_last_update_times)
        if self.loss_type == 'BPR':
            return logits[:, 0].flatten(), logits[:, 1:].flatten()
        return logits[:, 0].sigmoid().flatten(), logits[:, 1:].sigmoid().flatten()

    def calculate_loss(self, src_neighb_seq, src_neighb_seq_len, src_neighb_interact_times, cur_pred_times, test_dst,
                       dst_last_update_times):
        """
        the objective CRAFT is trained with: one negative per positive, BPR or BCE
        """
        positive, negative = self.predict(src_neighb_seq, src_neighb_seq_len, src_neighb_interact_times, cur_pred_times,
                                          test_dst, dst_last_update_times)
        if self.loss_type == 'BPR':
            loss = self.loss_fct(positive, negative)
        elif self.loss_type == 'BCE':
            loss = self.loss_fct(torch.cat([positive, negative], dim=0),
                                 torch.cat([torch.ones_like(positive), torch.zeros_like(negative)], dim=0))
        else:
            raise NotImplementedError(f"Loss type {self.loss_type} not implemented! Only BCE and BPR are supported!")
        predicts = torch.cat([positive, negative], dim=0)
        labels = torch.cat([torch.ones_like(positive), torch.zeros_like(negative)], dim=0)
        return loss, predicts, labels
