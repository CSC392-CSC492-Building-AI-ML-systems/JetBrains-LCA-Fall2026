import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms, datasets
from sklearn.cluster import KMeans
import lightly

# Define the custom SMoGModel class
class SMoGModel(nn.Module):
    def __init__(self, backbone, num_classes=10, num_prototypes=64, dim=128):
        super(SMoGModel, self).__init__()
        self.backbone = backbone
        self.projection_head = SMoGProjectionHead(dim, dim, num_classes)
        self.prediction_head = SMoGPredictionHead(dim, dim, num_classes)
        self.num_prototypes = num_prototypes
        self.dim = dim
        self.register_buffer('group_features', torch.zeros(num_prototypes, dim))
        self.register_buffer('momentum_weights', torch.ones(num_prototypes, dim))
        
    def forward(self, x):
        z = self.backbone(x)
        z = z.view(z.size(0), -1)
        encoded = self.projection_head(z)
        predicted = self.prediction_head(z)
        return encoded, predicted
    
    def cluster_features(self, features):
        kmeans = KMeans(n_clusters=self.num_prototypes, random_state=42)
        kmeans.fit(features.detach().cpu().numpy())
        return kmeans.cluster_centers_
    
    def reset_group_features(self):
        self.group_features.data.zero_()
        
    def reset_momentum_weights(self):
        self.momentum_weights.data.fill_(1.0)

# Define SMoGProjectionHead and SMoGPredictionHead if not available in the environment
class SMoGProjectionHead(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim):
        super(SMoGProjectionHead, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, out_dim)
        )
    
    def forward(self, x):
        return self.net(x)

class SMoGPredictionHead(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim):
        super(SMoGPredictionHead, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, out_dim)
        )
    
    def forward(self, x):
        return self.net(x)

# Create the backbone from ResNet18
backbone = torch.hub.load('pytorch/vision:v0.10.0', 'resnet18', pretrained=True)
backbone.fc = nn.Linear(backbone.fc.in_features, 128)
backbone = nn.Sequential(*list(backbone.children())[:-1])

# Create the SMoGModel instance
model = SMoGModel(backbone, num_classes=10, num_prototypes=64, dim=128)

# Create a memory bank using the MemoryBankModule from the lightly library
memory_bank = lightly.nn.NNMemoryBankModule(64, 128)

# Set up the device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
memory_bank.to(device)

# Apply SMoGTransform to CIFAR10 dataset
transform = SMoGTransform()
dataset = datasets.CIFAR10(root='./data', train=True, download=True, transform=transform)

# Create a DataLoader for the transformed dataset
dataloader = DataLoader(dataset, batch_size=64, shuffle=True, num_workers=2, collate_fn=SMoGCollateFunction())

# Define CrossEntropyLoss criterion and SGD optimizer
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.001, momentum=0.9)

# Training loop for 10 epochs
for epoch in range(10):
    total_loss = 0.0
    model.train()
    
    for batch_idx, (data, target) in enumerate(dataloader):
        data, target = data.to(device), target.to(device)
        
        # Update model's momentum
        model.reset_momentum_weights()
        
        # Encode inputs
        encoded, predicted = model(data)
        
        # Update group features
        model.reset_group_features()
        
        # Calculate loss
        loss = criterion(predicted, target)
        
        # Update the memory bank
        memory_bank.update(encoded)
        
        # Backward pass and optimization
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
    
    # Print average loss for the epoch
    print(f"Epoch {epoch + 1}, Average Loss: {total_loss / len(dataloader):.4f}")