import argparse
import torch
from avalanche.benchmarks import MNIST
from avalanche.benchmarks.scenarios import OnlineCLScenario
from avalanche.models import SimpleMLP
from avalanche.training.plugins import EvaluationPlugin
from avalanche.training.strategies import Replay
from avalanche.training.storage_policy import ReservoirSamplingBuffer
from torch.utils.data import DataLoader

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cuda', type=int, default=0, help='CUDA device ID')
    args = parser.parse_args()

    device = torch.device(f"cuda:{args.cuda}" if torch.cuda.is_available() else "cpu")

    # Create the MNIST benchmark
    mnist = MNIST()

    # Create the online continual learning scenario
    scenario = OnlineCLScenario.from_benchmark(mnist)

    # Define the model
    model = SimpleMLP(num_classes=10)
    model.to(device)

    # Define the storage policy for the Replay strategy
    storage_policy = ReservoirSamplingBuffer(max_size=1000)

    # Create the Replay strategy
    strategy = Replay(
        model,
        scenario,
        storage_policy=storage_policy,
        device=device
    )

    # Define metrics
    metrics = EvaluationPlugin(
        simple_accuracy,
        classification_report,
        confusion_matrix
    )

    # Training loop
    results = []
    for epoch in range(10):
        # Train on the online train stream
        train_loss, train_acc = strategy.train(
            scenario.train_stream,
            metrics=metrics,
            device=device
        )

        # Evaluate on the test stream
        test_acc, test_loss = strategy.test(
            scenario.test_stream,
            metrics=metrics,
            device=device
        )

        results.append({
            'epoch': epoch,
            'train_loss': train_loss,
            'train_acc': train_acc,
            'test_acc': test_acc,
            'test_loss': test_loss
        })

    print("Training and evaluation results:")
    for res in results:
        print(res)

if __name__ == "__main__":
    main()