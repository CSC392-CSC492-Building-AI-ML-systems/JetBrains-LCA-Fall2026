from nni import Model, ModelSpeedup, TaylorPruner, AGPPruner, QATQuantizer, DynamicLayerwiseDistiller, Quantizer
from torchvision import models
from torchvision.datasets import CIFAR10
from torchvision import transforms
from torch.utils.data import DataLoader
import torch
import torch.nn as nn
import numpy as np

def get_cifar10_loader(batch_size=64):
    transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
    ])
    train_dataset = CIFAR10('./data', train=True, download=True, transform=transform)
    test_dataset = CIFAR10('./data', train=False, download=True, transform=transform)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    return train_loader, test_loader

def evaluate(model, loader):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in loader:
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    return correct / total

# 1. Fine-tune ResNet18
model = models.resnet18(pretrained=True)
model.fc = nn.Linear(model.fc.in_features, 10)
train_loader, test_loader = get_cifar10_loader()
model = model.cuda()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
criterion = nn.CrossEntropyLoss()

for epoch in range(30):
    model.train()
    for images, labels in train_loader:
        images, labels = images.cuda(), labels.cuda()
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
    acc = evaluate(model, test_loader)
    print(f"Epoch {epoch+1}, Accuracy: {acc}")

# 2. Create teacher model
teacher_model = model.clone()
teacher_model.eval()

# 3. Create pruner
pruner_config = [
    {"type": "Conv2d", "sparse_ratio": 0.5}
]
pruner = TaylorPruner(model, pruner_config, 100, 30)
# Simulate pruning steps
for _ in range(100):
    pruner.step()
pruner_masks = pruner.get_masks()

# 4. Create quantizer
quantizer_config = [
    {"type": "Conv2d", "type": "BatchNorm2d", "quantization_type": "int8"}
]
quantizer = QATQuantizer(model, quantizer_config)
# Simulate starting at step 100
for _ in range(100):
    quantizer.step()

# 5. Create distiller
distiller_config = [
    {"type": "Conv2d", "method": "mse"}
]
distiller = DynamicLayerwiseDistiller(model, teacher_model, distiller_config)

# 6. Compress model using distiller
for _ in range(60):
    for _ in range(100):
        distiller.step()

# 7. Speed up model using masks
speedup_model = ModelSpeedup(model, pruner_masks)

# 8. Evaluate compressed model
compressed_acc = evaluate(speedup_model, test_loader)
print(f"Compressed Model Accuracy: {compressed_acc}")

# 9. Simulate quantization
quantized_model = Quantizer(speedup_model, quantizer_config)
# Apply quantization
quantized_model.quantize()

# 10. Evaluate quantized model
quantized_acc = evaluate(quantized_model, test_loader)
print(f"Quantized Model Accuracy: {quantized_acc}")