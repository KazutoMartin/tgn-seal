import argparse
import logging
import math
import numpy as np
import os
import pickle
import random
import time
import torch
from pathlib import Path

from evaluation.evaluation import eval_edge_prediction
from model.tgn import TGN
from utils.data_processing import get_data, compute_time_statistics
from utils.utils import EarlyStopMonitor, RandEdgeSampler, HybridHardEdgeSampler, get_neighbor_finder
from modules.loss import FastConvergenceFocalLoss

# torch.backends.cuda.enable_flash_sdp(False)
# torch.backends.cuda.enable_mem_efficient_sdp(False)
# torch.backends.cuda.enable_math_sdp(True)  # force the reference math backend everywhere


torch.manual_seed(0)
np.random.seed(0)

### Argument and global variables
parser = argparse.ArgumentParser("TGN self-supervised training")
parser.add_argument(
    "-d",
    "--data",
    type=str,
    help="Dataset name (eg. wikipedia or reddit)",
    default="wikipedia",
)
parser.add_argument("--bs", type=int, default=200, help="Batch_size")
parser.add_argument(
    "--prefix", type=str, default="", help="Prefix to name the checkpoints"
)
parser.add_argument(
    "--n_degree", type=int, default=10, help="Number of neighbors to sample"
)
parser.add_argument(
    "--n_head", type=int, default=2, help="Number of heads used in attention layer"
)
parser.add_argument("--n_epoch", type=int, default=5, help="Number of epochs")
parser.add_argument("--n_layer", type=int, default=1, help="Number of network layers")
parser.add_argument("--lr", type=float, default=0.0001, help="Learning rate")
parser.add_argument(
    "--patience", type=int, default=5, help="Patience for early stopping"
)
parser.add_argument("--n_runs", type=int, default=1, help="Number of runs")
parser.add_argument("--start_run", type=int, default=0, help="First output run index (zero-based)")
parser.add_argument("--seed", type=int, help="First training seed (defaults to start_run), incremented for each run")
parser.add_argument("--output_dir", type=Path, default=Path("."), help="Root for results, logs, models and checkpoints")
parser.add_argument("--drop_out", type=float, default=0.1, help="Dropout probability")
parser.add_argument("--gpu", type=int, default=0, help="Idx for the gpu to use")
parser.add_argument(
    "--node_dim", type=int, default=100, help="Dimensions of the node embedding"
)
parser.add_argument(
    "--time_dim", type=int, default=100, help="Dimensions of the time embedding"
)
parser.add_argument(
    "--backprop_every", type=int, default=1, help="Every how many batches to backprop"
)
parser.add_argument(
    "--use_memory",
    action="store_true",
    help="Whether to augment the model with a node memory",
)
parser.add_argument(
    "--embedding_module",
    type=str,
    default="time",
    choices=["graph_attention", "graph_sum", "identity", "time"],
    help="Type of embedding module",
)
parser.add_argument(
    "--message_function",
    type=str,
    default="identity",
    choices=["mlp", "identity"],
    help="Type of message function",
)
parser.add_argument(
    "--memory_updater",
    type=str,
    default="gru",
    choices=["gru", "rnn"],
    help="Type of memory updater",
)
parser.add_argument(
    "--aggregator", 
    type=str, 
    default="last", 
    choices=["last", "mean", "attention"],
    help="Type of message aggregator (last, mean, or attention)"
)
parser.add_argument(
    "--memory_update_at_end",
    action="store_true",
    help="Whether to update memory at the end or at the start of the batch",
)
parser.add_argument(
    "--message_dim", type=int, default=100, help="Dimensions of the messages"
)
parser.add_argument(
    "--memory_dim",
    type=int,
    default=172,
    help="Dimensions of the memory for " "each user",
)
parser.add_argument(
    "--different_new_nodes",
    action="store_true",
    help="Whether to use disjoint set of new nodes for train and val",
)
parser.add_argument(
    "--uniform",
    action="store_true",
    help="take uniform sampling from temporal neighbors",
)
parser.add_argument(
    "--randomize_features",
    action="store_true",
    help="Whether to randomize node features",
)
parser.add_argument(
    "--use_destination_embedding_in_message",
    action="store_true",
    help="Whether to use the embedding of the destination node as part of the message",
)
parser.add_argument(
    "--use_source_embedding_in_message",
    action="store_true",
    help="Whether to use the embedding of the source node as part of the message",
)
parser.add_argument(
    "--dyrep", action="store_true", help="Whether to run the dyrep model"
)

parser.add_argument(
    "--link_pred_module",
    type=str,
    default="transformer",
    choices=["transformer", "dgcnn", "gin", "sage", "gcn", "merge"],
    help="Type of link prediction module",
)

parser.add_argument(
    "--pooling",
    type=str,
    default="mean",
    choices=["mean", "target"],
    help="Pooling strategy for the graph transformer (mean or target)",
)

parser.add_argument(
    "--use_cache", action="store_true", help="Enable the flat incremental push cache"
)
parser.add_argument(
    "--use_layered_cache", action="store_true", help="Enable the multi-layer hop-partitioned cache"
)
parser.add_argument(
    "--n_hops", type=int, default=2, help="Number of hops for the enclosing subgraph passed to the link predictor"
)

parser.add_argument(
    "--loss",
    type=str,
    default="bce",
    choices=["bce", "focal"],
    help="Loss function selection: standard binary cross entropy ('bce') or focal loss ('focal')",
)
parser.add_argument(
    "--alpha",
    type=float,
    default=0.5,
    help="Alpha balancing factor for Focal Loss",
)
parser.add_argument(
    "--gamma",
    type=float,
    default=1.2,
    help="Gamma focusing parameter for Focal Loss (recommended range: [1.0, 1.5])",
)
parser.add_argument(
    "--sampler",
    type=str,
    default="rand",
    choices=["rand", "hybrid_hard"],
    help="Negative edge sampler selection: 'rand' for uniform or 'hybrid_hard' for 2-hop hard mining",
)
parser.add_argument(
    "--hard_ratio",
    type=float,
    default=0.7,
    help="Ratio of hard 2-hop negative samples when using hybrid_hard sampler",
)

parser.add_argument("--use_temporal_decay", action="store_true", help="Enable the lambda temporal decay heuristic")
parser.add_argument("--lambda_decay", type=float, default=0.9, help="Temporal decay base factor (default 0.9)")
parser.add_argument("--decay_scale", type=float, default=86400.0, help="Time scaling factor (seconds to days)")

parser.add_argument("--drnl_version", type=str, default="fast", choices=["original", "fast"], help="Which DRNL algorithm to run")
parser.add_argument("--drnl_distinct", action="store_true", help="Give src and dst different node labels")


parser.add_argument(
    "--flat_cache_max", type=int, default=150, help="Max edges for flat cache"
)
parser.add_argument(
    "--layered_cache_h1", type=int, default=20, help="Max edges for hop 1 in layered cache"
)
parser.add_argument(
    "--layered_cache_h2", type=int, default=60, help="Max edges for hop 2 in layered cache"
)
parser.add_argument(
    "--layered_cache_h3", type=int, default=180, help="Max edges for hop 3 in layered cache"
)

parser.add_argument(
    "--ttl", type=float, default=86400.0, help="Time to live window for the cache in seconds"
)

args = parser.parse_args()
first_seed = args.start_run if args.seed is None else args.seed
if args.start_run < 0 or args.n_runs < 1:
    parser.error("--start_run must be nonnegative and --n_runs must be positive")
if first_seed < 0 or first_seed + args.n_runs > 2**32:
    parser.error("All training seeds must be in [0, 2**32 - 1]")

BATCH_SIZE = args.bs
NUM_NEIGHBORS = args.n_degree
NUM_NEG = 1
NUM_EPOCH = args.n_epoch
NUM_HEADS = args.n_head
DROP_OUT = args.drop_out
GPU = args.gpu
DATA = args.data
NUM_LAYER = args.n_layer
LEARNING_RATE = args.lr
NODE_DIM = args.node_dim
TIME_DIM = args.time_dim
USE_MEMORY = args.use_memory
MESSAGE_DIM = args.message_dim
MEMORY_DIM = args.memory_dim
USE_CACHE = args.use_cache or args.use_layered_cache
USE_LAYERED_CACHE = args.use_layered_cache

for subdir in ("saved_models", "saved_checkpoints", "results", "log"):
    (args.output_dir / subdir).mkdir(parents=True, exist_ok=True)

### set up logger
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger()
logger.setLevel(logging.DEBUG)
fh = logging.FileHandler(args.output_dir / "log" / f"{time.time_ns()}-{os.getpid()}.log")
fh.setLevel(logging.DEBUG)
ch = logging.StreamHandler()
ch.setLevel(logging.WARN)
formatter = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
fh.setFormatter(formatter)
ch.setFormatter(formatter)
logger.addHandler(fh)
logger.addHandler(ch)
logger.info(args)

### Extract data for training, validation and testing
(
    node_features,
    edge_features,
    full_data,
    train_data,
    val_data,
    test_data,
    new_node_val_data,
    new_node_test_data,
) = get_data(
    DATA,
    different_new_nodes_between_val_and_test=args.different_new_nodes,
    randomize_features=args.randomize_features,
)

layered_capacities = {
    1: args.layered_cache_h1, 
    2: args.layered_cache_h2, 
    3: args.layered_cache_h3
}

# Initialize training neighbor finder to retrieve temporal graph
train_ngh_finder = get_neighbor_finder(
    train_data, args.uniform, use_layered_cache=USE_LAYERED_CACHE,
    drnl_version=args.drnl_version, drnl_distinct=args.drnl_distinct,
    use_temporal_decay=args.use_temporal_decay,
    flat_cache_max=args.flat_cache_max, 
    layered_cache_max=layered_capacities,
    ttl_window=args.ttl,
)

# Initialize validation and test neighbor finder to retrieve temporal graph
full_ngh_finder = get_neighbor_finder(
    full_data, args.uniform, use_layered_cache=USE_LAYERED_CACHE,
    drnl_version=args.drnl_version, drnl_distinct=args.drnl_distinct,
    use_temporal_decay=args.use_temporal_decay,
    flat_cache_max=args.flat_cache_max, 
    layered_cache_max=layered_capacities,
    ttl_window=args.ttl
)
# Initialize negative samplers. Set seeds for validation and testing so negatives are the same
# across different runs
# NB: in the inductive setting, negatives are sampled only amongst other new nodes
val_rand_sampler = RandEdgeSampler(full_data.sources, full_data.destinations, seed=0)
nn_val_rand_sampler = RandEdgeSampler(
    new_node_val_data.sources, new_node_val_data.destinations, seed=1
)
test_rand_sampler = RandEdgeSampler(full_data.sources, full_data.destinations, seed=2)
nn_test_rand_sampler = RandEdgeSampler(
    new_node_test_data.sources, new_node_test_data.destinations, seed=3
)

# Set device
device_string = "cuda:{}".format(GPU) if torch.cuda.is_available() else "cpu"
device = torch.device(device_string)

if device.type == "cuda":
    logger.info(
        "Using GPU: {} (device_string={}, CUDA_VISIBLE_DEVICES={})".format(
            torch.cuda.get_device_name(0), device_string, os.environ.get("CUDA_VISIBLE_DEVICES", "<not set>")
        )
    )
else:
    logger.warning(
        "CUDA NOT AVAILABLE -- running on CPU. This will be far slower and will "
        "invalidate any cache-speedup timing comparison for this run."
    )

# Compute time statistics
mean_time_shift_src, std_time_shift_src, mean_time_shift_dst, std_time_shift_dst = (
    compute_time_statistics(
        full_data.sources, full_data.destinations, full_data.timestamps
    )
)

for offset in range(args.n_runs):
    i = args.start_run + offset
    run_seed = first_seed + offset
    random.seed(run_seed)
    np.random.seed(run_seed)
    torch.manual_seed(run_seed)
    if args.sampler == "hybrid_hard":
        train_sampler = HybridHardEdgeSampler(
            train_data.sources, train_data.destinations, neighbor_finder=train_ngh_finder,
            hard_ratio=args.hard_ratio, hop=args.n_hops, seed=run_seed,
        )
    else:
        train_sampler = RandEdgeSampler(train_data.sources, train_data.destinations)

    run_name = f"{args.prefix}_{i}" if i else args.prefix
    results_path = args.output_dir / "results" / f"{run_name}.pkl"
    MODEL_SAVE_PATH = args.output_dir / "saved_models" / f"{run_name}-{args.data}.pth"

    def get_checkpoint_path(epoch):
        return args.output_dir / "saved_checkpoints" / f"{run_name}-{args.data}-{epoch}.pth"

    logger.info("Run %d, training seed %d, results %s", i, run_seed, results_path)

    # Initialize Model
    tgn = TGN(
        neighbor_finder=train_ngh_finder,
        node_features=node_features,
        edge_features=edge_features,
        device=device,
        n_layers=NUM_LAYER,
        n_heads=NUM_HEADS,
        dropout=DROP_OUT,
        use_memory=USE_MEMORY,
        message_dimension=MESSAGE_DIM,
        memory_dimension=MEMORY_DIM,
        memory_update_at_start=not args.memory_update_at_end,
        embedding_module_type=args.embedding_module,
        message_function=args.message_function,
        aggregator_type=args.aggregator,
        memory_updater_type=args.memory_updater,
        n_neighbors=NUM_NEIGHBORS,
        mean_time_shift_src=mean_time_shift_src,
        std_time_shift_src=std_time_shift_src,
        mean_time_shift_dst=mean_time_shift_dst,
        std_time_shift_dst=std_time_shift_dst,
        use_destination_embedding_in_message=args.use_destination_embedding_in_message,
        use_source_embedding_in_message=args.use_source_embedding_in_message,
        dyrep=args.dyrep,
        link_pred_module_type=args.link_pred_module,
        pooling_type=args.pooling,
        batch_size=BATCH_SIZE,
        use_cache=USE_CACHE,
        n_hops=args.n_hops,
        use_temporal_decay=args.use_temporal_decay,
        lambda_decay=args.lambda_decay,
        decay_scale=args.decay_scale
    )
    if args.loss == "focal":
        criterion = FastConvergenceFocalLoss(alpha=args.alpha, gamma=args.gamma)
    else:
        criterion = torch.nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(tgn.parameters(), lr=LEARNING_RATE)
    tgn = tgn.to(device)

    num_instance = len(train_data.sources)
    num_batch = math.ceil(num_instance / BATCH_SIZE)

    logger.info("num of training instances: {}".format(num_instance))
    logger.info("num of batches per epoch: {}".format(num_batch))
    idx_list = np.arange(num_instance)

    new_nodes_val_aps = []
    val_aps = []
    epoch_times = []
    total_epoch_times = []
    cache_hit_rates = []
    train_losses = []

    epoch_mean_extraction_ms = []
    epoch_mean_push_ms = []

    epoch_mean_drnl_ms = []

    # Reset peak memory stats before training loop starts
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    epoch_max_memory_mb = []

    early_stopper = EarlyStopMonitor(max_round=args.patience)
    for epoch in range(NUM_EPOCH):
        start_epoch = time.time()
        ###  Training
        train_ngh_finder.extraction_time_ms = 0.0
        train_ngh_finder.extraction_call_count = 0
        if USE_CACHE:
            train_ngh_finder.cache.push_time_ms = 0.0
            train_ngh_finder.cache.push_call_count = 0
        full_ngh_finder.extraction_time_ms = 0.0
        full_ngh_finder.extraction_call_count = 0

        train_ngh_finder.drnl_time_ms = 0.0
        train_ngh_finder.drnl_call_count = 0

        full_ngh_finder.drnl_time_ms = 0.0
        full_ngh_finder.drnl_call_count = 0

        # Reinitialize memory of the model at the start of each epoch
        if USE_MEMORY:
            tgn.memory.__init_memory__()

        # PREVENT CROSS-EPOCH LEAKS
        if USE_CACHE:
            train_ngh_finder.cache.reset_cache()
            full_ngh_finder.cache.reset_cache()

        # Train using only training graph
        tgn.set_neighbor_finder(train_ngh_finder)
        m_loss = []

        logger.info("start {} epoch".format(epoch))
        for k in range(0, num_batch, args.backprop_every):
            loss = 0
            optimizer.zero_grad()

            # Custom loop to allow to perform backpropagation only every a certain number of batches
            for j in range(args.backprop_every):
                batch_idx = k + j

                if batch_idx >= num_batch:
                    continue

                # if batch_idx % 10 == 0:
                logger.info("start {} batch".format(batch_idx))

                start_idx = batch_idx * BATCH_SIZE
                end_idx = min(num_instance, start_idx + BATCH_SIZE)
                sources_batch, destinations_batch = (
                    train_data.sources[start_idx:end_idx],
                    train_data.destinations[start_idx:end_idx],
                )
                edge_idxs_batch = train_data.edge_idxs[start_idx:end_idx]
                timestamps_batch = train_data.timestamps[start_idx:end_idx]

                size = len(sources_batch)
                if args.sampler == "hybrid_hard":
                    _, negatives_batch = train_sampler.sample(
                        size,
                        current_sources=sources_batch,
                        current_timestamps=timestamps_batch,
                    ) 
                else:
                    _, negatives_batch = train_sampler.sample(size)

                with torch.no_grad():
                    pos_label = torch.ones(size, dtype=torch.float, device=device)
                    neg_label = torch.zeros(size, dtype=torch.float, device=device)

                tgn = tgn.train()
                # Unpack density tensors
                pos_prob, neg_prob, pos_density, neg_density = tgn.compute_edge_probabilities(
                    sources_batch,
                    destinations_batch,
                    negatives_batch,
                    timestamps_batch,
                    edge_idxs_batch,
                    NUM_NEIGHBORS,
                )
                
                if args.loss == "focal" and args.link_pred_module == "transformer":
                    # Continuous Gamma Mapping hyperparameters
                    s = 10.0  # scaling slope
                    d_0 = 0.5 # inflection threshold
                    
                    pos_gamma = 0.0 + (2.0 - 0.0) * (1.0 - torch.sigmoid(s * (pos_density - d_0)))
                    neg_gamma = 0.0 + (2.0 - 0.0) * (1.0 - torch.sigmoid(s * (neg_density - d_0)))
                    
                    loss += criterion(pos_prob.view(-1), pos_label, pos_gamma) + criterion(
                        neg_prob.view(-1), neg_label, neg_gamma
                    )
                else:
                    # Fallback for standard BCE or non-transformer decoders
                    loss += criterion(pos_prob.view(-1), pos_label) + criterion(
                        neg_prob.view(-1), neg_label
                    )
            loss /= args.backprop_every
            loss.backward()

            # Training Stability Guardrail
            torch.nn.utils.clip_grad_norm_(tgn.parameters(), max_norm=1.0)

            optimizer.step()
            m_loss.append(loss.item())

            # PUSH NEW EDGES TO CACHE ENTITY
            if USE_CACHE:
                for s, d, t, e_idx in zip(sources_batch, destinations_batch, timestamps_batch, edge_idxs_batch):
                    train_ngh_finder.cache.push_edge(
                        src=s, dst=d, ts=t, edge_idx=e_idx, 
                        neighbor_finder=train_ngh_finder
                    )

            # Detach memory after 'args.backprop_every' number of batches so we don't backpropagate to
            # the start of time
            if USE_MEMORY:
                tgn.memory.detach_memory()

        epoch_time = time.time() - start_epoch
        epoch_times.append(epoch_time)

        mean_extract_ms = (
            train_ngh_finder.extraction_time_ms / train_ngh_finder.extraction_call_count
            if train_ngh_finder.extraction_call_count > 0 else 0.0
        )
        mean_push_ms = (
            train_ngh_finder.cache.push_time_ms / train_ngh_finder.cache.push_call_count
            if USE_CACHE and train_ngh_finder.cache.push_call_count > 0 else 0.0
        )
        mean_drnl_ms = (
            train_ngh_finder.drnl_time_ms / train_ngh_finder.drnl_call_count
            if train_ngh_finder.drnl_call_count > 0 else 0.0
        )
        
        epoch_mean_extraction_ms.append(mean_extract_ms)
        epoch_mean_push_ms.append(mean_push_ms)
        epoch_mean_drnl_ms.append(mean_drnl_ms)
        

        # Cache analysis
        if USE_CACHE:
            hits = train_ngh_finder.cache.cache_hits
            misses = train_ngh_finder.cache.cache_misses
            total_queries = hits + misses
            if total_queries > 0:
                epoch_hit_rate = hits / total_queries
                cache_hit_rates.append(epoch_hit_rate)
                logger.info("Cache Hit Rate: {:.2f}% (Hits: {}, Misses: {})".format(
                    epoch_hit_rate * 100, hits, misses
                ))

        ### Validation
        # Validation uses the full graph
        tgn.set_neighbor_finder(full_ngh_finder)

        if USE_MEMORY:
            # Backup memory at the end of training, so later we can restore it and use it for the
            # validation on unseen nodes
            train_memory_backup = tgn.memory.backup_memory()

        val_ap, val_auc = eval_edge_prediction(
            model=tgn,
            negative_edge_sampler=val_rand_sampler,
            data=val_data,
            n_neighbors=NUM_NEIGHBORS,
            batch_size=BATCH_SIZE,
        )
        if USE_MEMORY:
            val_memory_backup = tgn.memory.backup_memory()
            # Restore memory we had at the end of training to be used when validating on new nodes.
            # Also backup memory after validation so it can be used for testing (since test edges are
            # strictly later in time than validation edges)
            tgn.memory.restore_memory(train_memory_backup)

        # Validate on unseen nodes
        nn_val_ap, nn_val_auc = eval_edge_prediction(
            model=tgn,
            negative_edge_sampler=val_rand_sampler,
            data=new_node_val_data,
            n_neighbors=NUM_NEIGHBORS,
            batch_size=BATCH_SIZE,
        )

        if USE_MEMORY:
            # Restore memory we had at the end of validation
            tgn.memory.restore_memory(val_memory_backup)

        new_nodes_val_aps.append(nn_val_ap)
        val_aps.append(val_ap)
        train_losses.append(np.mean(m_loss))

        # Measure peak allocated memory (in MB)
        if device.type == "cuda":
            peak_mb = torch.cuda.max_memory_reserved(device) / (1024 ** 2)
        else:
            peak_mb = 0.0
        epoch_max_memory_mb.append(peak_mb)

        # Save temporary results to disk
        pickle.dump(
            {
                "run_idx": i,
                "seed": run_seed,
                "val_aps": val_aps,
                "new_nodes_val_aps": new_nodes_val_aps,
                "train_losses": train_losses,
                "epoch_times": epoch_times,
                "total_epoch_times": total_epoch_times,
                "cache_hit_rates": cache_hit_rates,
                "mean_extraction_ms": epoch_mean_extraction_ms,
                "mean_push_ms": epoch_mean_push_ms,
                "mean_drnl_ms":epoch_mean_drnl_ms,
                "epoch_max_gpu_memory_mb": epoch_max_memory_mb,
            },
            open(results_path, "wb"),
        )

        total_epoch_time = time.time() - start_epoch
        total_epoch_times.append(total_epoch_time)

        logger.info("epoch: {} took {:.2f}s".format(epoch, total_epoch_time))
        logger.info("Epoch mean loss: {}".format(np.mean(m_loss)))
        logger.info("val auc: {}, new node val auc: {}".format(val_auc, nn_val_auc))
        logger.info("val ap: {}, new node val ap: {}".format(val_ap, nn_val_ap))

        # Early stopping
        if early_stopper.early_stop_check(val_ap):
            logger.info(
                "No improvement over {} epochs, stop training".format(
                    early_stopper.max_round
                )
            )
            logger.info(f"Loading the best model at epoch {early_stopper.best_epoch}")
            best_model_path = get_checkpoint_path(early_stopper.best_epoch)
            tgn.load_state_dict(torch.load(best_model_path))
            logger.info(
                f"Loaded the best model at epoch {early_stopper.best_epoch} for inference"
            )
            tgn.eval()
            break
        else:
            torch.save(tgn.state_dict(), get_checkpoint_path(epoch))

        logger.info("end {} epoch".format(epoch))

    # Training has finished, we have loaded the best model, and we want to backup its current
    # memory (which has seen validation edges) so that it can also be used when testing on unseen
    # nodes
    if USE_MEMORY:
        val_memory_backup = tgn.memory.backup_memory()

    ### Test
    logger.info("start test process")
    tgn.embedding_module.neighbor_finder = full_ngh_finder
    test_ap, test_auc = eval_edge_prediction(
        model=tgn,
        negative_edge_sampler=test_rand_sampler,
        data=test_data,
        n_neighbors=NUM_NEIGHBORS,
        batch_size=BATCH_SIZE,
    )

    if USE_MEMORY:
        tgn.memory.restore_memory(val_memory_backup)

    # Test on unseen nodes
    nn_test_ap, nn_test_auc = eval_edge_prediction(
        model=tgn,
        negative_edge_sampler=nn_test_rand_sampler,
        data=new_node_test_data,
        n_neighbors=NUM_NEIGHBORS,
        batch_size=BATCH_SIZE,
    )

    logger.info(
        "Test statistics: Old nodes -- auc: {}, ap: {}".format(test_auc, test_ap)
    )
    logger.info(
        "Test statistics: New nodes -- auc: {}, ap: {}".format(nn_test_auc, nn_test_ap)
    )

    final_max_mem_mb = (
        torch.cuda.max_memory_reserved(device) / (1024 ** 2)
        if device.type == "cuda"
        else 0.0
    )

    # Save results for this run
    pickle.dump(
        {
            "run_idx": i,
            "seed": run_seed,
            "val_aps": val_aps,
            "new_nodes_val_aps": new_nodes_val_aps,
            "test_ap": test_ap,
            "new_node_test_ap": nn_test_ap,
            "epoch_times": epoch_times,
            "train_losses": train_losses,
            "total_epoch_times": total_epoch_times,
            "cache_hit_rates": cache_hit_rates,
            "mean_extraction_ms": epoch_mean_extraction_ms,
            "mean_push_ms": epoch_mean_push_ms,
            "mean_drnl_ms":epoch_mean_drnl_ms,
            "max_gpu_memory_mb": final_max_mem_mb,
            "epoch_max_gpu_memory_mb": epoch_max_memory_mb,
        },
        open(results_path, "wb"),
    )

    logger.info("Saving TGN model")
    if USE_MEMORY:
        # Restore memory at the end of validation (save a model which is ready for testing)
        tgn.memory.restore_memory(val_memory_backup)
    torch.save(tgn.state_dict(), MODEL_SAVE_PATH)
    logger.info("TGN model saved")
