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
        criterion=torch.nn.CrossEntropyLoss(),
        optimizer=torch.optim.Adam(model.parameters(), lr=0.01),
        storage_policy=storage_policy,
        device=device
    )

    # Prepare data loaders for the scenario
    train_loader = DataLoader(scenario.train_stream[0].dataset, batch_size=32, shuffle=True)
    test_loader = DataLoader(scenario.test_stream[0].dataset, batch_size=32, shuffle=False)

    # Define evaluation plugin
    eval_plugin = EvaluationPlugin(
        accuracy_metrics=("all",),
        accuracy_metrics=("task",),
        loggers=None
    )

    # Training loop
    results = []
    for ep in range(5):  # Number of epochs
        for task in scenario.train_stream:
            train_loader = DataLoader(task.dataset, batch_size=32, shuffle=True)
            strategy.train(train_loader, device=device)
        
        # Evaluate on the test stream
        for task in scenario.test_stream:
            test_loader = DataLoader(task.dataset, batch_size=32, shuffle=False)
            acc = strategy.evaluate(test_loader, device=device)
            results.append(acc)

    print("Evaluation results:", results)

if __name__ == "__main__":
    main()