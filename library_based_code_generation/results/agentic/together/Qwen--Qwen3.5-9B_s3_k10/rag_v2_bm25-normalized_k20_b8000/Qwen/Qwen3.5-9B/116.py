import os
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms, models
from avalanche.benchmarks import StreamBenchmark
from avalanche.models import Naive
from avalanche.training.plugins import EvaluationPlugin
from avalanche.training.supervised import ContinualLearning
from avalanche.evaluation.metrics import accuracy_metrics, loss_metrics
from avalanche.logging import TensorboardLogger, StandardLogger, TextLogger
from avalanche.benchmarks.utils import split_dataset_by_experience
from torch.optim import SGD
from torch.optim.lr_scheduler import CosineAnnealingLR

# Hyperparameters
BATCH_SIZE = 32
LEARNING_RATE = 0.1
NUM_EPOCHS_PER_TASK = 5
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
LOG_DIR = "./logs/clear_experiment"
SEED = 42

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def create_model():
    model = models.resnet18(pretrained=True)
    for param in model.parameters():
        param.requires_grad = True
    return model

def create_transforms():
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    test_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    return train_transform, test_transform

def create_clear_benchmark(dataset, num_classes, seed):
    # Simulating a stream of experiences for CLEAR benchmark
    # In a real scenario, you would use the actual CLEAR dataset loader
    # Here we create a synthetic stream for demonstration purposes
    experiences = []
    for i in range(5):
        subset = torch.utils.data.Subset(dataset, list(range(i * len(dataset) // 5, (i + 1) * len(dataset) // 5)))
        experiences.append(subset)
    
    # Create a simple stream benchmark
    benchmark = StreamBenchmark.from_experiences(experiences, num_classes=num_classes)
    return benchmark

def main():
    set_seed(SEED)
    
    # Initialize model
    model = create_model()
    model = model.to(DEVICE)
    
    # Define transforms
    train_transform, test_transform = create_transforms()
    
    # Load dataset (using CIFAR-10 as a placeholder for demonstration)
    from torchvision.datasets import CIFAR10
    dataset = CIFAR10(root="./data", train=True, download=True, transform=train_transform)
    num_classes = 10
    
    # Create CLEAR benchmark
    benchmark = create_clear_benchmark(dataset, num_classes, SEED)
    
    # Set up loggers
    os.makedirs(LOG_DIR, exist_ok=True)
    tensorboard_logger = TensorboardLogger(log_dir=LOG_DIR)
    text_logger = TextLogger(path=f"{LOG_DIR}/results.txt")
    stdout_logger = StandardLogger()
    
    # Define evaluation plugin
    eval_plugin = EvaluationPlugin(
        accuracy_metrics(),
        loss_metrics(),
        loggers=[tensorboard_logger, text_logger, stdout_logger]
    )
    
    # Define continual learning strategy
    strategy = Naive(
        model,
        benchmark,
        train_mb_size=BATCH_SIZE,
        train_epochs=NUM_EPOCHS_PER_TASK,
        device=DEVICE,
        eval_mb_size=BATCH_SIZE,
        eval_plugin=eval_plugin,
        optimizer=SGD(model.parameters(), lr=LEARNING_RATE),
        scheduler=CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS_PER_TASK)
    )
    
    # Run training loop
    for exp_idx, (train_stream, test_stream) in enumerate(benchmark):
        print(f"Training on experience {exp_idx + 1}")
        strategy.train(train_stream)
        strategy.eval(test_stream)
        
        # Save model after each experience
        torch.save(model.state_dict(), f"{LOG_DIR}/model_exp_{exp_idx + 1}.pth")
    
    # Generate accuracy matrix and compute CLEAR metrics
    # This part would typically involve more complex logic to compute the full confusion matrix
    # and then calculate the CLEAR metric based on the accumulated results from the evaluation plugin
    print("Training and evaluation completed. Check logs for results.")

if __name__ == "__main__":
    main()