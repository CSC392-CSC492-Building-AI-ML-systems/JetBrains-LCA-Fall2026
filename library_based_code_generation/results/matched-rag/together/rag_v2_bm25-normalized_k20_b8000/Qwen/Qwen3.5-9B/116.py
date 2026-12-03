import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms, models
from tqdm import tqdm
import logging
from datetime import datetime

from avalanche.benchmarks import StreamBenchmark
from avalanche.models import PyTorchModelWithStaticFwd
from avalanche.training.plugins import EvaluationPlugin
from avalanche.training.supervised import Naive
from avalanche.metrics import RunningAccuracy, ClassificationError, ConfusionMatrix
from avalanche.logging import TensorboardLogger, StreamLogger, FileLogger
from avalanche.evaluation.metrics import loss_metrics, accuracy_metrics, memory_metrics

# Set random seeds for reproducibility
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

# Define hyperparameters
HYPERS = {
    'batch_size': 32,
    'lr': 0.1,
    'momentum': 0.9,
    'weight_decay': 0.0005,
    'num_workers': 4,
    'seed': 42,
    'log_dir': './logs/clear_experiment',
    'text_log_file': './logs/clear_experiment.txt'
}

# Create learning rate scheduler
def create_scheduler(optimizer, num_epochs_per_exp=10):
    return optim.lr_scheduler.StepLR(optimizer, step_size=num_epochs_per_exp // 2, gamma=0.5)

# Define main function
def main():
    # Set seed
    set_seed(HYPERS['seed'])
    
    # Initialize ResNet18 model
    model = models.resnet18(pretrained=False)
    num_classes = 10  # Assuming 10 classes for demonstration
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    model = PyTorchModelWithStaticFwd(model)
    
    # Define normalization and transformations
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
    
    # Set up logging
    os.makedirs(HYPERS['log_dir'], exist_ok=True)
    tensorboard_logger = TensorboardLogger(log_dir=HYPERS['log_dir'])
    stream_logger = StreamLogger()
    file_logger = FileLogger(HYPERS['text_log_file'])
    
    # Define evaluation plugin
    eval_plugin = EvaluationPlugin(
        RunningAccuracy(),
        ClassificationError(),
        ConfusionMatrix(),
        loss_metrics=True,
        memory_metrics=True,
        log_to_console=True,
        log_to_file=True,
        log_to_tensorboard=True
    )
    
    # Create CLEAR benchmark (using a synthetic stream for demonstration)
    # In a real scenario, you would use a specific dataset like CelebA or CIFAR-100
    # Here we simulate a stream benchmark
    from avalanche.benchmarks import StreamBenchmark
    from torchvision.datasets import CIFAR100
    
    # Load dataset
    train_dataset = CIFAR100(root='./data', train=True, download=True, transform=train_transform)
    test_dataset = CIFAR100(root='./data', train=False, download=True, transform=test_transform)
    
    # Create a simple stream (in practice, use a more complex stream generation)
    stream = StreamBenchmark.from_dataset(
        train_dataset,
        test_dataset,
        num_experiences=5,
        experience_size=2000,
        seed=HYPERS['seed']
    )
    
    # Move model to device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    
    # Define optimizer
    optimizer = optim.SGD(model.parameters(), lr=HYPERS['lr'], momentum=HYPERS['momentum'], weight_decay=HYPERS['weight_decay'])
    
    # Create learning rate scheduler
    scheduler = create_scheduler(optimizer)
    
    # Define continual learning strategy
    strategy = Naive(
        model,
        optimizer,
        train_mb_size=HYPERS['batch_size'],
        train_epochs=10,
        device=device,
        n_workers=HYPERS['num_workers'],
        eval_mb_size=HYPERS['batch_size'],
        train_transform=train_transform,
        test_transform=test_transform,
        eval_plugin=eval_plugin,
        logger=stream_logger
    )
    
    # Training loop
    for exp_idx, exp in enumerate(stream):
        print(f"Training on experience {exp_idx + 1}/{len(stream)}")
        
        # Train
        strategy.train(exp)
        
        # Save model
        torch.save(model.state_dict(), f"./models/resnet18_exp{exp_idx + 1}.pth")
        
        # Evaluate on test stream
        test_exp = stream.get_test_exp(exp_idx)
        strategy.eval(test_exp)
        
        # Log results
        logger = stream_logger.get_logger()
        logger.log(f"Experience {exp_idx + 1} completed")
        file_logger.log(f"Experience {exp_idx + 1} completed")
        
        # Update scheduler
        scheduler.step()
    
    # Generate accuracy matrix and compute CLEAR metrics
    from avalanche.benchmarks.utils import concat_streams
    from avalanche.metrics import classification_error
    
    # Flatten the benchmark to get all test sets
    all_test_streams = []
    for i in range(len(stream)):
        test_exp = stream.get_test_exp(i)
        all_test_streams.append(test_exp.dataset)
    
    if all_test_streams:
        combined_test = concat_streams(all_test_streams)
        combined_loader = DataLoader(combined_test, batch_size=HYPERS['batch_size'], shuffle=False)
        
        # Evaluate on combined test set
        strategy.eval(combined_loader)
        
        # Log final results
        logger = stream_logger.get_logger()
        logger.log("Final evaluation completed")
        file_logger.log("Final evaluation completed")
        
        # Print accuracy matrix
        print("Accuracy Matrix:")
        print(logger.get_accuracy_matrix())
        
        # Compute CLEAR metrics
        clear_metrics = logger.get_clear_metrics()
        print(f"FORGOTTEN: {clear_metrics['FORGOTTEN']}")
        print(f"STABILITY: {clear_metrics['STABILITY']}")
        print(f"PLASTICITY: {clear_metrics['PLASTICITY']}")
        print(f"OVERALL: {clear_metrics['OVERALL']}")
        
        # Log CLEAR metrics to file
        file_logger.log(f"FORGOTTEN: {clear_metrics['FORGOTTEN']}")
        file_logger.log(f"STABILITY: {clear_metrics['STABILITY']}")
        file_logger.log(f"PLASTICITY: {clear_metrics['PLASTICITY']}")
        file_logger.log(f"OVERALL: {clear_metrics['OVERALL']}")

if __name__ == "__main__":
    main()