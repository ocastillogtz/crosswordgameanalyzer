from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

import torch

class AddGaussianNoise:
    def __init__(self, std=0.02):
        self.std = std
    def __call__(self, tensor):
        return tensor + torch.randn_like(tensor) * self.std

class RandomHorizontal5pxCrop:
    def __call__(self, img):
        w, h = img.size  # PIL image

        choice = torch.randint(0, 3, (1,)).item()

        if choice == 0:
            return img  # no crop
        elif choice == 1:
            return transforms.functional.crop(img, 0, 5, h, w - 5)  # crop left 5 px
        else:
            return transforms.functional.crop(img, 0, 0, h, w - 5)  # crop right 5 px

# --------------------------
# TRANSFORMS
# --------------------------

train_transforms = transforms.Compose([
    transforms.Grayscale(1),
    RandomHorizontal5pxCrop(),
    transforms.RandomRotation(5),
    transforms.Resize((50, 50)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,)),
    AddGaussianNoise(0.02)
])

val_transforms = transforms.Compose([
    transforms.Grayscale(1),
    transforms.Resize((50, 50)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

# --------------------------
# DATASETS (separate objects)
# --------------------------

full_dataset = datasets.ImageFolder(
    root="single_letters",
    transform=train_transforms
)

val_dataset_full = datasets.ImageFolder(
    root="single_letters",
    transform=val_transforms
)

# --------------------------
# SPLIT INDICES
# --------------------------

val_ratio = 0.2
val_size = int(len(full_dataset) * val_ratio)
train_size = len(full_dataset) - val_size

train_dataset, _ = random_split(full_dataset, [train_size, val_size])
_, val_dataset   = random_split(val_dataset_full, [train_size, val_size])

# --------------------------
# LOADERS
# --------------------------

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader   = DataLoader(val_dataset, batch_size=32, shuffle=False)