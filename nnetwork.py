import torch
import torch.nn as nn
import torch.nn.functional as F


class SymbolCNN(nn.Module):
    def __init__(self, num_classes):
        super().__init__()

        # Convolutional NN
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)

        self.relu = nn.ReLU()
        self.maxpool = nn.MaxPool2d(2, 2)

        # regardless of the input size we adapt it to work with this NN
        self.adaptive_pool = nn.AdaptiveAvgPool2d((4, 4))

        self.dropout = nn.Dropout(0.3)

        # Fully connected head
        self.fc1 = nn.Linear(128 * 4 * 4, 256)
        self.fc2 = nn.Linear(256, num_classes)

    def forward(self, x):
        # Conv block 1
        x = self.maxpool(self.relu(self.conv1(x)))

        # Conv block 2
        x = self.maxpool(self.relu(self.conv2(x)))

        # Conv block 3
        x = self.maxpool(self.relu(self.conv3(x)))

        # Force fixed size
        x = self.adaptive_pool(x)

        # Flatten
        x = torch.flatten(x, 1)
        # print("Flattened size:", x.shape)  # optional debug

        # Fully connected
        x = self.dropout(self.relu(self.fc1(x)))
        x = self.fc2(x)

        return x
