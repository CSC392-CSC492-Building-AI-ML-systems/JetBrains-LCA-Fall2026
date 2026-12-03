import torch
import torchrec
from torchrec.distributed import initialize_and_test_parameters
from torchrec.distributed.data import _shuffle_and_load_data_for_rank
from torchrec.distributed.model_parallel import _setup_cpu_model_and_opt
from torchrec.distributed.optim import _get_default_rtol_and_atol
from torchrec.distributed.optim import convert_optimizer_type_and_kwargs
from torchrec.distributed.optim import should_compute
from torchrec.distributed.optim import _update_and_evict
from torchrec.distributed.optim import test_should_compute
from torchrec.distributed.optim import compute_and_output_dist
from torchrec.distributed.optim import create_module_and_freeze
from torchrec.distributed.optim import _get_batch_inputs_and_shardable_parameters
from torchrec.distributed.optim import calculate_shard_sizes_and_offsets
from torchrec.distributed.optim import _calculate_rw_shard_sizes_and_offsets
from torchrec.distributed.optim import _calculate_cw_shard_sizes_and_offsets
from torchrec.distributed.optim import test_trace_and_script
from torchrec.distributed.optim import _generate_dmps_and_batch
from torchrec.distributed.optim import _pin_and_move
from torchrec.distributed.optim import gen_model_and_input
from torchrec.distributed.optim import seed_and_log
from torchrec.distributed.optim import _update_and_evict
from torchrec.distributed.optim import test_dataset_train_val_and_test_sets
from torchrec.distributed.optim import _get_default_rtol_and_atol
from torchrec.distributed.optim import _calculate_rw_shard_sizes_and_offsets
from torchrec.distributed.optim import _calculate_cw_shard_sizes_and_offsets
from torchrec.distributed.optim import convert_optimizer_type_and_kwargs

def _get_random_dataloader(num_embeddings, batch_size, pin_memory):
    from torch.utils.data import DataLoader, TensorDataset
    import random
    
    total_samples = 1000
    features = torch.randn(total_samples, num_embeddings)
    labels = torch.randint(0, 2, (total_samples,))
    
    dataset = TensorDataset(features, labels)
    
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        pin_memory=pin_memory
    )

def train(num_embeddings, embedding_dim, dense_arch_sizes, over_arch_sizes, learning_rate):
    # Initialize process group, device, rank, and backend
    torchrec.distributed.initialize(
        backend="nccl",
        init_method="env://",
        world_size=1,
        rank=0,
        local_rank=0
    )
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rank = torch.distributed.get_rank()
    world_size = torch.distributed.get_world_size()
    
    # Construct DLRM model
    model = torchrec.distributed.DLRM(
        embedding_dim=embedding_dim,
        num_embeddings=num_embeddings,
        dense_arch_sizes=dense_arch_sizes,
        over_arch_sizes=over_arch_sizes,
        device=device
    )
    
    # Enable optimizer fusion
    optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate)
    
    # Distribute model across devices
    model = torchrec.distributed.DistributedDataParallel(model, device_ids=[device])
    
    # Overlap communication, compute, and device transfer
    # This is typically handled by the training loop in distributed settings
    # For demonstration, we'll use a simple training loop
    
    dataloader = _get_random_dataloader(num_embeddings, 32, True)
    
    for epoch in range(5):
        model.train()
        for batch_features, batch_labels in dataloader:
            batch_features = batch_features.to(device)
            batch_labels = batch_labels.to(device)
            
            optimizer.zero_grad()
            output = model(batch_features)
            loss = torch.nn.functional.cross_entropy(output, batch_labels)
            loss.backward()
            optimizer.step()
    
    return model

if __name__ == "__main__":
    train(
        num_embeddings=1000,
        embedding_dim=128,
        dense_arch_sizes=[256, 128],
        over_arch_sizes=[256, 128],
        learning_rate=0.01
    )