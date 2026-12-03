import argparse
from avalanche.benchmarks import create_benchmark
from avalanche.models import SimpleMLP
from avalanche.training.plugins import EvaluationPlugin
from avalanche.training.strategies import Naive
from torch.optim import SGD
from torch.nn import CrossEntropyLoss
from avalanche.training.loggers import TextLogger, InteractiveLogger, CSVLogger, TensorboardLogger
from avalanche.metrics import accuracy_metrics, loss_metrics, class_accuracy_metrics, amca_metrics, forgetting_metrics, backward_transfer_metrics, forward_transfer_metrics, cpu_usage_metrics, timing_metrics, ram_usage_metrics, gpu_usage_metrics, disk_usage_metrics, mac_metrics, labels_repartition_metrics
from avalanche.training.utils import check_model_and_optimizer

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', type=str, default='cpu', help='Device to use for computations')
    args = parser.parse_args()

    device = args.device

    # 2. Define transformations
    train_transform = None  # Placeholder for actual transforms if needed
    test_transform = None   # Placeholder for actual transforms if needed

    # 3. Create a benchmark using the MNIST dataset
    benchmark = create_benchmark('mnist', train_transform=train_transform, test_transform=test_transform)

    # 4. Create a simple MLP model
    num_classes = benchmark.num_classes
    model = SimpleMLP(num_classes=num_classes)

    # 5. Define various loggers
    text_logger = TextLogger()
    interactive_logger = InteractiveLogger()
    csv_logger = CSVLogger()
    tensorboard_logger = TensorboardLogger()

    # 6. Define an evaluation plugin
    metrics_list = [
        accuracy_metrics(),
        loss_metrics(),
        class_accuracy_metrics(),
        amca_metrics(),
        forgetting_metrics(),
        backward_transfer_metrics(),
        forward_transfer_metrics(),
        cpu_usage_metrics(),
        timing_metrics(),
        ram_usage_metrics(),
        gpu_usage_metrics(),
        disk_usage_metrics(),
        mac_metrics(),
        labels_repartition_metrics()
    ]
    
    eval_plugin = EvaluationPlugin(
        metrics_list,
        loggers=[text_logger, interactive_logger, csv_logger, tensorboard_logger]
    )

    # 7. Create a Naive continual learning strategy
    optimizer = SGD(model.parameters(), lr=0.01)
    loss_fn = CrossEntropyLoss()
    
    strategy = Naive(
        model,
        optimizer,
        loss_fn,
        eval_plugin=eval_plugin
    )

    # 8. Train the model on the benchmark's training stream and evaluate it on the benchmark's test stream
    print("Starting training...")
    for experience in benchmark.train_stream:
        result = strategy.train(experience)
        print(f"Experience {result.experience_idx}:")
        print(f"  Accuracy: {result.accuracy}")
        print(f"  Loss: {result.loss}")
        print(f"  Number of examples: {result.n_examples}")
        print()

    # 9. After all experiences, print all the metrics stored by the evaluation plugin
    print("Final Metrics:")
    for metric_name, metric_value in eval_plugin.metrics.items():
        print(f"  {metric_name}: {metric_value}")

if __name__ == "__main__":
    main()