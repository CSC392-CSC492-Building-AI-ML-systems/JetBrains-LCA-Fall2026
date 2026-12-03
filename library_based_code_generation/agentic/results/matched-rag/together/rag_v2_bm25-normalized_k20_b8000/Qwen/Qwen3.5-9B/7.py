import argparse
from avalanche.benchmarks import create_benchmark
from avalanche.models import MLP
from avalanche.training.plugins import EvaluationPlugin
from avalanche.training.strategies import Naive
from torch import nn
from torch.optim import SGD
from torch.nn import CrossEntropyLoss
from avalanche.training.loggers import TextLogger, InteractiveLogger, CSVLogger, TensorboardLogger
from avalanche.metrics import accuracy_metrics, loss_metrics, class_accuracy_metrics, amca_metrics, forgetting_metrics, backward_transfer_metrics, forward_transfer_metrics, cpu_usage_metrics, timing_metrics, ram_usage_metrics, gpu_usage_metrics, disk_usage_metrics, mac_metrics, labels_repartition_metrics
from avalanche.training.utils import check_model_and_optimizer

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()

    device = args.device

    # 2. Define transformations
    train_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    test_transform = train_transform

    # 3. Create benchmark
    benchmark = create_benchmark('MNIST', train_transform, test_transform)

    # 4. Create model
    num_classes = benchmark.num_classes
    model = MLP(num_classes=num_classes)

    # 5. Define loggers
    text_logger = TextLogger()
    interactive_logger = InteractiveLogger()
    csv_logger = CSVLogger()
    tensorboard_logger = TensorboardLogger()

    # 6. Define evaluation plugin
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

    # 7. Create strategy
    optimizer = SGD(model.parameters(), lr=0.01)
    loss_fn = CrossEntropyLoss()
    
    strategy = Naive(
        model,
        optimizer,
        loss_fn,
        eval_plugin=eval_plugin
    )

    # 8. Train and evaluate
    for exp_idx, exp in enumerate(benchmark.train_stream):
        strategy.train(exp)
        strategy.evaluate(benchmark.test_stream)
        print(f"Experience {exp_idx + 1} completed.")

    # 9. Print all metrics
    print("All metrics stored by the evaluation plugin:")
    for metric in eval_plugin.metrics:
        print(f"Metric: {metric}")
        if hasattr(metric, 'compute'):
            try:
                result = metric.compute()
                print(f"  Result: {result}")
            except Exception as e:
                print(f"  Error computing: {e}")

if __name__ == '__main__':
    import torch
    import transforms
    main()