"""
PyTorch Neural Network Architecture for Drug-Drug Interaction
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

class DrugInteractionModel(nn.Module):
    """
    Feedforward Neural Network (FNN) / Multi-Layer Perceptron (MLP)
    for binary classification of Drug-Drug Interaction risks.
    """
    def __init__(self, input_size: int = 14):
        super(DrugInteractionModel, self).__init__()
        self.fc1 = nn.Linear(input_size, 64)
        self.fc2 = nn.Linear(64, 32)
        self.fc3 = nn.Linear(32, 1)
        self.dropout = nn.Dropout(0.3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = F.relu(self.fc2(x))
        x = torch.sigmoid(self.fc3(x))
        return x
