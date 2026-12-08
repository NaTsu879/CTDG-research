import argparse
import sys
import torch


def get_link_prediction_args(is_evaluation: bool = False):
    """
    get the args for the link prediction task
    :param is_evaluation: boolean, whether in the evaluation process
    :return:
    """
    # arguments
    parser = argparse.ArgumentParser('Interface for the link prediction task')
    parser.add_argument('--dataset_name', type=str, help='dataset to be used')
    parser.add_argument('--batch_size', type=int, default=200, help='batch size')
    parser.add_argument('--multi_negs_batch_size', type=int, default=20, help='batch size')
    parser.add_argument('--model_name', type=str, default='DyGFormer', help='name of the model, note that EdgeBank is only applicable for evaluation')
    parser.add_argument('--gpu', type=int, default=0, help='number of gpu to use')
    parser.add_argument('--output_dim', type=int, default=172, help='dimension of the output embedding')
    parser.add_argument('--embedding_size', type=int, default=172, help='dimension of the output embedding')
    parser.add_argument('--num_neighbors', type=int, default=20, help='number of neighbors to sample for each node')
    parser.add_argument('--top_k_intent', type=int, default=20, help='top K most similar neighbors to keep based on behavioral intent in CRAFTV2')
    parser.add_argument('--save_model_path', type=str, default='./saved_models/')
    parser.add_argument('--dataset_path', type=str, default='./data/')
    parser.add_argument('--sample_neighbor_strategy', type=str, default='recent', choices=['uniform', 'recent', 'time_interval_aware'], help='how to sample historical neighbors')
    parser.add_argument('--time_scaling_factor', default=1e-6, type=float, help='the hyperparameter that controls the sampling preference with time interval, '
                        'a large time_scaling_factor tends to sample more on recent links, 0.0 corresponds to uniform sampling, '
                        'it works when sample_neighbor_strategy == time_interval_aware')
    parser.add_argument('--num_walk_heads', type=int, default=8, help='number of heads used for the attention in walk encoder')
    parser.add_argument('--num_heads', type=int, default=2, help='number of heads used in attention layer')
    parser.add_argument('--walk_length', type=int, default=1, help='length of each random walk')
    parser.add_argument('--time_gap', type=int, default=2000, help='time gap for neighbors to compute node features')
    parser.add_argument('--time_feat_dim', type=int, default=100, help='dimension of the time embedding')
    parser.add_argument('--position_feat_dim', type=int, default=172, help='dimension of the position embedding')
    parser.add_argument('--edge_bank_memory_mode', type=str, default='unlimited_memory', help='how memory of EdgeBank works', 
                        choices=['unlimited_memory', 'time_window_memory', 'repeat_threshold_memory'])
    parser.add_argument('--time_window_mode', type=str, default='fixed_proportion', help='how to select the time window size for time window memory', 
                        choices=['fixed_proportion', 'repeat_interval'])
    parser.add_argument('--patch_size', type=int, default=1, help='patch size')
    parser.add_argument('--channel_embedding_dim', type=int, default=50, help='dimension of each channel embedding')
    parser.add_argument('--max_input_sequence_length', type=int, default=64, help='maximal length of the input sequence of each node')
    parser.add_argument('--learning_rate', type=float, default=0.0001, help='learning rate')
    parser.add_argument('--dropout', type=float, default=0.1, help='dropout rate')
    parser.add_argument('--scale', type=float, default=12, help='scale the scores')
    parser.add_argument('--num_epochs', type=int, default=200, help='number of epochs')
    parser.add_argument('--optimizer', type=str, default='Adam', choices=['SGD', 'Adam', 'RMSprop'], help='name of optimizer')
    parser.add_argument('--weight_decay', type=float, default=0.0, help='weight decay')
    parser.add_argument('--patience', type=int, default=15, help='patience for early stopping')
    parser.add_argument('--val_ratio', type=float, default=0.15, help='ratio of validation set')
    parser.add_argument('--test_ratio', type=float, default=0.15, help='ratio of test set')
    parser.add_argument('--num_runs', type=int, default=1, help='number of runs')
    parser.add_argument('--seed', type=int, default=0, help='seed')
    parser.add_argument('--test_interval_epochs', type=int, default=10, help='how many epochs to perform testing once')
    parser.add_argument('--is_bipartite', type=bool, default=False, help='the dataset is bipartite')
    parser.add_argument('--negative_sample_strategy', type=str, default='random', choices=['random', 'historical', 'inductive'], help='strategy for the negative edge sampling')
    parser.add_argument('--load_best_configs', action='store_true', default=False, help='whether to load the best configurations')
    parser.add_argument('--use_edge_feat', action='store_true', default=False, help='whether to use edge feat')
    parser.add_argument('--load_pretrained', action='store_true', default=False)
    parser.add_argument('--use_node_feat', action='store_true', default=False, help='whether to use node feat')
    parser.add_argument('--use_bn', action='store_true', default=False)
    parser.add_argument('--use_bias', action='store_true', default=False)
    parser.add_argument('--use_act', action='store_true', default=False)
    parser.add_argument('--act_type', type=str, default='ReLU')
    parser.add_argument('--use_feat', action='store_true', default=False)
    parser.add_argument('--time_enc', action='store_true', default=False)
    parser.add_argument('--use_mixer', action='store_true', default=False)
    parser.add_argument('--use_positional', action='store_true', default=False)
    parser.add_argument('--use_neighbor', action='store_true', default=False)
    parser.add_argument('--use_layernorm', action='store_true', default=False, help='whether to use layer_norm for embedding')
    parser.add_argument('--num_layers', type=int, default=2, help='number of model layers')
    parser.add_argument('--num_mixer_layers', type=int, default=2, help='number of mlp mixer layers')
    parser.add_argument('--merge', type=str, default='cat', help='model for merge two embeddings')
    parser.add_argument('--version', type=str)
    parser.add_argument('--hidden_dropout', type=float, default=0.5, help='dropout rate for hidden layers')
    parser.add_argument('--hidden_act', type=str, default='gelu', help='activation function for hidden layers')
    parser.add_argument('--loss', type=str, default='BCE', help='loss function type')
    parser.add_argument('--inner_size', type=int, default=256, help='intermediate size in feed-forward layer')
    parser.add_argument('--attn_dropout_prob', type=float, default=0.5, help='dropout rate for attention layers')
    parser.add_argument('--layer_norm_eps', type=float, default=1e-12, help='epsilon for layer normalization')
    parser.add_argument('--initializer_range', type=float, default=0.02, help='stddev for initializing weight')
    parser.add_argument('--shuffle', action='store_true', help='whether to shuffle the training set')
    parser.add_argument('--use_pos', action='store_true', default=False, help='whether to use position embedding')
    parser.add_argument('--step', type=int, default=1, help='step for the random walk')
    parser.add_argument('--use_mean', action='store_true', default=False, help='whether to use mean in transformer')
    parser.add_argument('--output_cat_time_intervals', action='store_true', default=False, help='whether to concatenate elapsed time encoding in CRAFT')
    parser.add_argument('--output_cat_repeat_times', action='store_true', default=False, help='whether to concatenate repeat time encoding in CRAFT')
    parser.add_argument('--input_cat_time_intervals', action='store_true', default=False, help='whether to use time encoding instead of positional encoding in CRAFT')
    parser.add_argument('--num_output_layer', type=int, default=1, help='number of output layers in CRAFT')
    parser.add_argument('--collision_check', action='store_true', default=False, help='whether to check collision in train')
    parser.add_argument('--emb_dropout_prob', type=float, default=0.1, help='dropout rate for embedding')
    parser.add_argument('--use_mrr_val', action='store_true', default=False, help='whether to use mrr for validation')
    parser.add_argument('--skip_connection', action='store_true', default=False, help='whether to use skip connection in CRAFT')
    parser.add_argument('--fusion_mode', type=str, default='projected', choices=['projected', 'simple'], help='fusion mode for CRAFTV4 (projected or simple)')
    parser.add_argument('--no_reciprocity', action='store_true', default=False, help='ablate the reciprocity readout in MYMODEL, CRAFTV7 and CRAFTV8, which makes MYMODEL identical to CRAFT and CRAFTV7 identical to CRAFTV4')
    parser.add_argument('--no_behavior_gate', action='store_true', default=False, help='ablate the behavioral-intent gated fusion in CRAFTV7, which makes CRAFTV7 identical to MYMODEL')
    parser.add_argument('--no_history_memory', action='store_true', default=False, help='ablate the long-range memory readout in CRAFTV8')
    parser.add_argument('--no_covisit', action='store_true', default=False, help='ablate the co-visit closure readout in CRAFTV8; with --no_reciprocity and --no_history_memory too, CRAFTV8 is identical to CRAFT')
    parser.add_argument('--covisit_window', type=int, default=20, help='largest number of interactions apart two visits of one source may be to count as a co-visit in CRAFTV8')
    parser.add_argument('--covisit_max_pairs', type=int, default=100000000, help='cap on the co-visits indexed by CRAFTV8; the window stops growing before it is exceeded, so the index fits in host memory')
    parser.add_argument('--save_test_ranks', action='store_true', default=False, help='save the reciprocal rank of every test edge with its source, destination and time, for failure analyses')
    parser.add_argument('--history_pooling', type=str, default='attention', choices=['attention', 'mean'], help="CRAFTV10's history reading: CRAFT's target-aware cross-attention, or a candidate-independent mean (the ablation without target-aware matching)")
    parser.add_argument('--identity_refresh', type=str, default='sum', choices=['sum', 'mean', 'refresh_only', 'none'], help="CRAFTV11's candidate identity: static ID embedding plus a time-decayed sum of its recent neighbours' embeddings ('sum'), the same with normalised weights ('mean'), the refreshed part only ('refresh_only'), or the static ID only ('none', CRAFTV9)")
    parser.add_argument('--num_refresh_neighbors', type=int, default=10, help="CRAFTV11: number of recent neighbours of each candidate used to refresh its identity")
    parser.add_argument('--maa_power', type=float, default=1.1, help='CRAFT_MAA: power p of the Lp normalisation of the attention weights (1 = softmax, i.e. CRAFT)')
    parser.add_argument('--id_dropout', type=float, default=0.0, help="CRAFTV14: in training, the share of candidates whose learned identity is replaced by their live audience, so the scorer learns to use the audience")
    parser.add_argument('--no_diffusion', action='store_true', default=False, help="CRAFTV16 ablation: every anchor keeps a fixed spread instead of one growing with elapsed time")
    parser.add_argument('--risk_features', type=str, default='exposure', choices=['exposure', 'popularity', 'both'], help="CRAFTV15's risk channel: exposure-normalised hit rates ('exposure'), raw popularity, recent popularity and age of the same width ('popularity', the control), or both ('both', the nested test of what exposure adds beyond popularity)")
    parser.add_argument('--risk_window_quantile', type=float, default=0.5, help="CRAFTV15: a node is at risk while its last link is at most w old, w being this quantile of the gaps between a node's consecutive training links")
    parser.add_argument('--staleness_simulation', action='store_true', default=False, help="CRAFTV11: scale each candidate's learned identity by its staleness, links at the training cutoff / links now; in training the cutoff is simulated at a random time within the evaluation horizon")
    parser.add_argument('--scalar_encoding', type=str, default='multiscale', choices=['projected', 'multiscale'], help="how CRAFTV10 encodes the candidate's elapsed time and repeat count: 'multiscale' keeps their magnitude, 'projected' is CRAFT's LayerNorm(Linear(x)), which collapses it (the control)")
    parser.add_argument('--covisit_gpu_max_gb', type=float, default=4.0, help='largest size of the CRAFTV8 co-visit indexes (both splits) that is kept on the GPU; larger ones are queried on the CPU, which is much slower')
    try:
        args = parser.parse_args()
        args.device = f'cuda:{args.gpu}' if torch.cuda.is_available() and args.gpu >= 0 else 'cpu'
    except:
        parser.print_help()
        sys.exit()

    if args.load_best_configs:
        load_link_prediction_best_configs(args=args)
        
    return args


def load_link_prediction_best_configs(args: argparse.Namespace):
    """
    load the best configurations for the link prediction task
    :param args: argparse.Namespace
    :return:
    """
    # model specific settings
    if args.model_name == 'TGAT':
        args.num_neighbors = 20
        args.num_layers = 2
        if args.dataset_name in ['enron', 'CanParl', 'UNvote']:
            args.dropout = 0.2
        else:
            args.dropout = 0.1
        if args.dataset_name in ['reddit', 'CanParl', 'UNtrade']:
            args.sample_neighbor_strategy = 'uniform'
        else:
            args.sample_neighbor_strategy = 'recent'
    elif args.model_name in ['JODIE', 'DyRep', 'TGN']:
        args.num_neighbors = 10
        args.num_layers = 1
        if args.model_name == 'JODIE':
            if args.dataset_name in ['mooc', 'USLegis']:
                args.dropout = 0.2
            elif args.dataset_name in ['lastfm']:
                args.dropout = 0.3
            elif args.dataset_name in ['uci', 'UNtrade']:
                args.dropout = 0.4
            elif args.dataset_name in ['CanParl']:
                args.dropout = 0.0
            else:
                args.dropout = 0.1
        elif args.model_name == 'DyRep':
            if args.dataset_name in ['mooc', 'lastfm', 'enron', 'uci', 'CanParl', 'USLegis', 'Contacts']:
                args.dropout = 0.0
            else:
                args.dropout = 0.1
        else:
            assert args.model_name == 'TGN'
            if args.dataset_name in ['mooc', 'UNtrade']:
                args.dropout = 0.2
            elif args.dataset_name in ['lastfm', 'CanParl']:
                args.dropout = 0.3
            elif args.dataset_name in ['enron', 'SocialEvo']:
                args.dropout = 0.0
            else:
                args.dropout = 0.1
        if args.model_name in ['TGN', 'DyRep']:
            if args.dataset_name in ['CanParl'] or (args.model_name == 'TGN' and args.dataset_name == 'UNvote'):
                args.sample_neighbor_strategy = 'uniform'
            else:
                args.sample_neighbor_strategy = 'recent'
    elif args.model_name == 'CAWN':
        args.time_scaling_factor = 1e-6
        if args.dataset_name in ['mooc', 'SocialEvo', 'uci', 'Flights', 'UNtrade', 'UNvote', 'Contacts']:
            args.num_neighbors = 64
        elif args.dataset_name in ['lastfm', 'CanParl']:
            args.num_neighbors = 128
        else:
            args.num_neighbors = 32
        if args.dataset_name in ['CanParl']:
            args.dropout = 0.0
        else:
            args.dropout = 0.1
        args.sample_neighbor_strategy = 'time_interval_aware'
    elif args.model_name == 'EdgeBank':
        if args.negative_sample_strategy == 'random':
            if args.dataset_name in ['wikipedia', 'reddit', 'uci', 'Flights']:
                args.edge_bank_memory_mode = 'unlimited_memory'
            elif args.dataset_name in ['mooc', 'lastfm', 'enron', 'CanParl', 'USLegis']:
                args.edge_bank_memory_mode = 'time_window_memory'
                args.time_window_mode = 'fixed_proportion'
            elif args.dataset_name in ['UNtrade', 'UNvote', 'Contacts']:
                args.edge_bank_memory_mode = 'time_window_memory'
                args.time_window_mode = 'repeat_interval'
            else:
                assert args.dataset_name == 'SocialEvo'
                args.edge_bank_memory_mode = 'repeat_threshold_memory'
        elif args.negative_sample_strategy == 'historical':
            if args.dataset_name in ['uci', 'CanParl', 'USLegis']:
                args.edge_bank_memory_mode = 'time_window_memory'
                args.time_window_mode = 'fixed_proportion'
            elif args.dataset_name in ['mooc', 'lastfm', 'enron', 'UNtrade', 'UNvote', 'Contacts']:
                args.edge_bank_memory_mode = 'time_window_memory'
                args.time_window_mode = 'repeat_interval'
            else:
                assert args.dataset_name in [
                    'wikipedia', 'reddit', 'SocialEvo', 'Flights']
                args.edge_bank_memory_mode = 'repeat_threshold_memory'
        else:
            assert args.negative_sample_strategy == 'inductive'
            if args.dataset_name in ['USLegis']:
                args.edge_bank_memory_mode = 'time_window_memory'
                args.time_window_mode = 'fixed_proportion'
            elif args.dataset_name in ['uci', 'UNvote']:
                args.edge_bank_memory_mode = 'time_window_memory'
                args.time_window_mode = 'repeat_interval'
            else:
                assert args.dataset_name in ['wikipedia', 'reddit', 'mooc', 'lastfm', 'myket', 'enron',
                                             'SocialEvo', 'Flights', 'CanParl', 'UNtrade', 'Contacts']
                args.edge_bank_memory_mode = 'repeat_threshold_memory'
    elif args.model_name == 'TCL':
        args.num_neighbors = 20
        args.num_layers = 2
        if args.dataset_name in ['SocialEvo', 'uci', 'UNtrade', 'UNvote', 'Contacts']:
            args.dropout = 0.0
        elif args.dataset_name in ['CanParl']:
            args.dropout = 0.2
        elif args.dataset_name in ['USLegis']:
            args.dropout = 0.3
        else:
            args.dropout = 0.1
        if args.dataset_name in ['reddit', 'CanParl', 'USLegis', 'UNtrade', 'UNvote']:
            args.sample_neighbor_strategy = 'uniform'
        else:
            args.sample_neighbor_strategy = 'recent'
    elif args.model_name == 'GraphMixer':
        args.num_layers = 2
        if args.dataset_name in ['wikipedia']:
            args.num_neighbors = 30
        elif args.dataset_name in ['reddit', 'lastfm']:
            args.num_neighbors = 10
        else:
            args.num_neighbors = 20
        if args.dataset_name in ['wikipedia', 'reddit', 'enron']:
            args.dropout = 0.5
        elif args.dataset_name in ['mooc', 'uci', 'USLegis']:
            args.dropout = 0.4
        elif args.dataset_name in ['lastfm', 'UNvote']:
            args.dropout = 0.0
        elif args.dataset_name in ['SocialEvo']:
            args.dropout = 0.3
        elif args.dataset_name in ['Flights', 'CanParl']:
            args.dropout = 0.2
        else:
            args.dropout = 0.1
        if args.dataset_name in ['CanParl', 'UNtrade', 'UNvote']:
            args.sample_neighbor_strategy = 'uniform'
        else:
            args.sample_neighbor_strategy = 'recent'
    elif args.model_name in ['DyGFormer']:
        args.num_layers = 2
        if args.dataset_name in ['reddit']:
            args.max_input_sequence_length = 64
            args.patch_size = 2
        elif args.dataset_name in ['mooc', 'enron', 'Flights', 'USLegis', 'UNtrade']:
            args.max_input_sequence_length = 256
            args.patch_size = 8
        elif args.dataset_name in ['lastfm']:
            args.max_input_sequence_length = 512
            args.patch_size = 16
        elif args.dataset_name in ['CanParl']:
            args.max_input_sequence_length = 2048
            args.patch_size = 64
        elif args.dataset_name in ['UNvote']:
            args.max_input_sequence_length = 128
            args.patch_size = 4
        else:
            args.max_input_sequence_length = 32
            args.patch_size = 1
        assert args.max_input_sequence_length % args.patch_size == 0
        if args.dataset_name in ['reddit', 'UNvote']:
            args.dropout = 0.2
        elif args.dataset_name in ['enron', 'USLegis', 'UNtrade', 'Contacts']:
            args.dropout = 0.0
        else:
            args.dropout = 0.1
    elif args.model_name in ['CRAFT', 'CRAFT_MAA', 'CRAFTV2', 'CRAFTv2', 'craftv2', 'CRAFTV3', 'CRAFTv3', 'craftv3',
                             'CRAFTV4', 'CRAFTv4', 'craftv4', 'CRAFTV5', 'CRAFTv5', 'craftv5',
                             'MYMODEL', 'MyModel', 'mymodel', 'CRAFTV7', 'CRAFTv7', 'craftv7',
                             'CRAFTV8', 'CRAFTv8', 'craftv8', 'CRAFTV9', 'CRAFTv9', 'craftv9', 'CRAFTV9_POS',
                             'CRAFTV10', 'CRAFTv10', 'craftv10', 'CRAFTV11', 'CRAFTv11', 'craftv11', 'CRAFTV12', 'CRAFTv12', 'craftv12', 'CRAFTV13', 'CRAFTv13', 'craftv13', 'CRAFTV14', 'CRAFTv14', 'craftv14', 'CRAFTV15', 'CRAFTV16']:
        # the per-dataset budget reported for CRAFT, shared by every CRAFT-family model so that they are all
        # trained under the same settings:
        # (num_neighbors, hidden_dropout, attn_dropout_prob, emb_dropout_prob, num_layers, batch_size, embedding_size)
        mymodel_configs = {
            'uci': (30, 0.3, 0.2, 0.2, 1, 200, 64),
            'wikipedia': (120, 0.1, 0.1, 0.2, 1, 200, 64),
            'reddit': (120, 0.1, 0.2, 0.1, 1, 200, 64),
            'mooc': (30, 0.1, 0.1, 0.1, 2, 200, 64),
            'Flights': (90, 0.2, 0.2, 0.2, 1, 200, 64),
            'lastfm': (120, 0.1, 0.1, 0.1, 1, 200, 64),
            'GoogleLocal': (60, 0.2, 0.1, 0.2, 2, 200, 128),
            'Flickr': (90, 0.1, 0.1, 0.2, 1, 400, 128),
            'YouTube': (90, 0.2, 0.2, 0.2, 2, 400, 128),
            'Taobao': (60, 0.2, 0.1, 0.2, 2, 400, 128),
            'Yelp': (60, 0.2, 0.2, 0.2, 2, 400, 128),
            'ML-20M': (60, 0.2, 0.2, 0.2, 1, 400, 128),
            'WikiLink': (60, 0.2, 0.2, 0.2, 1, 400, 128),
            'tgbl-review': (120, 0.1, 0.2, 0.1, 1, 200, 128),
            'tgbl-coin': (60, 0.2, 0.2, 0.2, 1, 200, 128),
            'tgbl-comment': (60, 0.2, 0.1, 0.2, 1, 200, 128),
            'tgbl-flight': (90, 0.2, 0.2, 0.2, 1, 200, 128),
        }
        if args.dataset_name in mymodel_configs:
            args.num_neighbors, args.hidden_dropout, args.attn_dropout_prob, args.emb_dropout_prob, \
                args.num_layers, args.batch_size, args.embedding_size = mymodel_configs[args.dataset_name]
        args.sample_neighbor_strategy = 'recent'
        args.loss = 'BPR'
        # the rest of the recipe follows the CRAFT paper, so that the only difference between a CRAFT run
        # and a MYMODEL run is the model: --shuffle --num_output_layer 2 --use_pos
        # --output_cat_time_intervals. Validation selects the model by average precision, as in the paper;
        # MRR is a test-time metric only, so use_mrr_val is deliberately left off.
        args.use_pos = True
        args.output_cat_time_intervals = True
        args.num_output_layer = 2
        args.shuffle = True
        # the repeat-count block is what separates CRAFT-R (seen-dominant) from CRAFT (unseen-dominant)
        args.output_cat_repeat_times = args.dataset_name in ['wikipedia', 'reddit', 'mooc', 'lastfm', 'uci',
                                                             'Flights', 'tgbl-coin', 'tgbl-flight']
    else:
        raise ValueError(f"Wrong value for model_name {args.model_name}!")

