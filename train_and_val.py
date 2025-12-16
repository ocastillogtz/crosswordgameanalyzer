import torch
import torch.nn as nn
import torch.optim as optim
from nnetwork import SymbolCNN
from data_train_and_val import train_loader, val_loader

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

num_classes = len(train_loader.dataset.dataset.classes)
model = SymbolCNN(num_classes=num_classes).to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)


def train_model(model, train_loader, val_loader, criterion, optimizer, epochs=10):
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)

        # Compute average train loss
        train_loss = running_loss / len(train_loader.dataset)

        # ----------------------------
        # VALIDATION LOOP
        # ----------------------------
        model.eval()
        val_loss = 0.0
        correct = 0
        total = 0

        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(device)
                labels = labels.to(device)

                outputs = model(images)
                loss = criterion(outputs, labels)
                val_loss += loss.item() * images.size(0)

                _, predicted = torch.max(outputs, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

        val_loss = val_loss / len(val_loader.dataset)
        val_accuracy = correct / total

        print(f"Epoch [{epoch+1}/{epochs}] "
              f"Train Loss: {train_loss:.4f} "
              f"Val Loss: {val_loss:.4f} "
              f"Val Acc: {val_accuracy:.4f}")


def load_model():
    model = SymbolCNN(num_classes=num_classes).to(device)
    model.load_state_dict(torch.load("symbol_cnn.pth",weights_only=True, map_location=device))
    model.eval()
    return model

if __name__ == "__main__":

    train_model(
        model,
        train_loader,
        val_loader,
        criterion,
        optimizer,
        epochs=30
    )
    torch.save(model.state_dict(), "symbol_cnn.pth")
