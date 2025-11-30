# resnet18_train.py
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

# ==========================================
# CONFIG
# ==========================================
OUTPUT_DIR = "results_resnet18"
os.makedirs(OUTPUT_DIR, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Running on:", DEVICE)

BATCH_SIZE = 32
EPOCHS = 5
LR = 1e-4
NUM_CLASSES = 10   # proxy dataset

# ==========================================
# DATASET — using FakeData as proxy
# ==========================================
transform = transforms.Compose([
    transforms.Resize((224, 224)),   # ResNet input size
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

from torchvision.datasets import FakeData

train_dataset = FakeData(size=2000, image_size=(3, 224, 224),
                         num_classes=NUM_CLASSES, transform=transform)
test_dataset = FakeData(size=400, image_size=(3, 224, 224),
                        num_classes=NUM_CLASSES, transform=transform)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE)

# ==========================================
# MODEL — ResNet18 pretrained
# ==========================================
model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
model = model.to(DEVICE)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LR)

# ==========================================
# TRAINING
# ==========================================
train_losses = []
test_accs = []

for epoch in range(1, EPOCHS + 1):
    model.train()
    running_loss = 0
    pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS}")

    for imgs, labels in pbar:
        imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)

        optimizer.zero_grad()
        outputs = model(imgs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    avg_loss = running_loss / len(train_loader)
    train_losses.append(avg_loss)

    # Evaluation
    model.eval()
    preds, trues = [], []
    with torch.no_grad():
        for imgs, labels in test_loader:
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
            outputs = model(imgs)
            _, predicted = torch.max(outputs, 1)
            preds.extend(predicted.cpu().numpy())
            trues.extend(labels.cpu().numpy())

    acc = accuracy_score(trues, preds)
    test_accs.append(acc)

    print(f"Epoch {epoch} | Loss={avg_loss:.4f} | Acc={acc:.4f}")

# Save model
torch.save(model.state_dict(), f"{OUTPUT_DIR}/resnet18_model.pt")

# Confusion Matrix
cm = confusion_matrix(trues, preds)
plt.figure(figsize=(7, 6))
sns.heatmap(cm, cmap="Blues", annot=False)
plt.title(f"ResNet18 Confusion Matrix (Acc={acc:.4f})")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.savefig(f"{OUTPUT_DIR}/confusion_matrix.png", dpi=300)
plt.close()

# Loss Plot
plt.plot(train_losses, marker='o')
plt.title("ResNet18 Training Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.savefig(f"{OUTPUT_DIR}/train_loss.png", dpi=300)
plt.close()

print("Training finished. Results saved in results_resnet18/")
