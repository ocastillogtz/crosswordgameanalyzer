import torch
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

# Optional noise transform
class AddGaussianNoise:
    def __init__(self, std=0.02):
        self.std = std

    def __call__(self, tensor):
        return tensor + torch.randn_like(tensor) * self.std




# --------------------------
# TRANSFORMS
# --------------------------

train_transforms = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.RandomRotation(8),
    transforms.Resize((64, 64)),
    transforms.ToTensor(),
    AddGaussianNoise(0.02),
    transforms.Normalize((0.5,), (0.5,))
])

val_transforms = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((64, 64)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])


# --------------------------
# DATASET (unsplit)
# --------------------------

full_dataset = datasets.ImageFolder(
    root="single_letters",
    transform=train_transforms   # temp (will override for val)
)

# --------------------------
# SPLIT into train/validation
# --------------------------

val_ratio = 0.2  # 20% validation
val_size = int(len(full_dataset) * val_ratio)
train_size = len(full_dataset) - val_size

train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])

# Assign validation transform to validation split
val_dataset.dataset.transform = val_transforms


# --------------------------
# LOADERS
# --------------------------

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader   = DataLoader(val_dataset, batch_size=32, shuffle=False)

print("Train samples:", len(train_dataset))
print("Val samples:", len(val_dataset))
print("Classes:", full_dataset.classes)