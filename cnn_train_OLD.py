# cnn_train.py
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix, accuracy_score
import seaborn as sns
import pickle
from tqdm import tqdm

# Config
OUTPUT_DIR = "results"
os.makedirs(OUTPUT_DIR, exist_ok=True)
BATCH_SIZE = 32
EPOCHS = 8
LR = 1e-3
NUM_CLASSES = 10    # proxy; change to actual number for real KSA labels
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Use torchvision FakeData as a proxy (3x64x64 RGB images)
transform = transforms.Compose([
    transforms.Resize((64,64)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
])

train_dataset = datasets.FakeData(size=2000, image_size=(3,64,64), num_classes=NUM_CLASSES, transform=transform)
test_dataset  = datasets.FakeData(size=400,  image_size=(3,64,64), num_classes=NUM_CLASSES, transform=transform)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
test_loader  = DataLoader(test_dataset,  batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

# Simple CNN (lightweight)
class SimpleCNN(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3,32,3,padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32,64,3,padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64,128,3,padding=1), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128*8*8, 256),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(256, num_classes)
        )
    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

model = SimpleCNN(num_classes=NUM_CLASSES).to(DEVICE)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LR)

# Training loop
train_losses = []
test_accs = []

for epoch in range(1, EPOCHS+1):
    model.train()
    pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS}")
    running_loss = 0.0
    for imgs, labels in pbar:
        imgs = imgs.to(DEVICE)
        labels = labels.to(DEVICE)
        optimizer.zero_grad()
        outputs = model(imgs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()*imgs.size(0)
    epoch_loss = running_loss / len(train_loader.dataset)
    train_losses.append(epoch_loss)

    # Evaluation
    model.eval()
    preds = []
    trues = []
    with torch.no_grad():
        for imgs, labels in test_loader:
            imgs = imgs.to(DEVICE)
            labels = labels.to(DEVICE)
            outputs = model(imgs)
            _, predicted = torch.max(outputs, 1)
            preds.extend(predicted.cpu().numpy())
            trues.extend(labels.cpu().numpy())
    acc = accuracy_score(trues, preds)
    test_accs.append(acc)
    print(f"Epoch {epoch} loss {epoch_loss:.4f} | test acc {acc:.4f}")

# Save model and metrics
torch.save(model.state_dict(), os.path.join(OUTPUT_DIR, "cnn_model.pt"))
with open(os.path.join(OUTPUT_DIR, "train_losses.pkl"), "wb") as f:
    pickle.dump(train_losses, f)
with open(os.path.join(OUTPUT_DIR, "test_accs.pkl"), "wb") as f:
    pickle.dump(test_accs, f)

# Confusion matrix and plot
cm = confusion_matrix(trues, preds)
plt.figure(figsize=(8,6))
sns.heatmap(cm, annot=False, cmap="Blues")
plt.title(f"Confusion Matrix (acc={test_accs[-1]:.4f})")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.savefig(os.path.join(OUTPUT_DIR, "confusion_matrix.png"), dpi=300)
plt.close()

# Plot training curve
plt.figure()
plt.plot(range(1, EPOCHS+1), train_losses, marker='o')
plt.xlabel("Epoch")
plt.ylabel("Train Loss")
plt.title("Training Loss")
plt.savefig(os.path.join(OUTPUT_DIR, "train_loss.png"), dpi=300)
plt.close()

print("Training finished. Results saved under:", OUTPUT_DIR)
