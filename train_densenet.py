import os
import copy
import time
import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

import matplotlib.pyplot as plt


#기본 설정

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

data_dir = "dataset"

batch_size = 32
num_workers = 0
num_epochs_stage1 = 10
num_epochs_stage2 = 10

# ImageNet 평균/표준편차 (전이학습에서는 거의 공식처럼 사용)
mean = [0.485, 0.456, 0.406]
std  = [0.229, 0.224, 0.225]


# 데이터 전처리 & DataLoader

train_transforms = transforms.Compose([
    transforms.RandomResizedCrop(224),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean, std),
])

val_test_transforms = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean, std),
])

train_dataset = datasets.ImageFolder(os.path.join(data_dir, "train"), transform=train_transforms)
val_dataset   = datasets.ImageFolder(os.path.join(data_dir, "val"),   transform=val_test_transforms)
test_dataset  = datasets.ImageFolder(os.path.join(data_dir, "test"),  transform=val_test_transforms)

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,  num_workers=num_workers)
val_loader   = DataLoader(val_dataset,   batch_size=batch_size, shuffle=False, num_workers=num_workers)
test_loader  = DataLoader(test_dataset,  batch_size=batch_size, shuffle=False, num_workers=num_workers)

class_names = train_dataset.classes
num_classes = len(class_names)
print("Classes:", class_names)


# DenseNet121 모델

def get_densenet121(num_classes: int):
    """
    ImageNet으로 학습된 DenseNet121을 불러오고
    마지막 classifier만 현재 꽃 클래스 개수에 맞게 교체.
    """
    try:
        # 최신 torchvision 스타일
        from torchvision.models import DenseNet121_Weights
        weights = DenseNet121_Weights.IMAGENET1K_V1
        model = models.densenet121(weights=weights)
    except Exception:
        # 구버전 호환 (pretrained=True가 있을 때)
        model = models.densenet121(pretrained=True)

    # 기존 classifier 교체
    in_features = model.classifier.in_features
    model.classifier = nn.Linear(in_features, num_classes)

    return model


model = get_densenet121(num_classes)
model = model.to(device)

for name, param in model.features.named_parameters():
    param.requires_grad = False

params_to_update = [p for p in model.parameters() if p.requires_grad]
print("Trainable params (Stage1):", len(params_to_update))

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(params_to_update, lr=1e-3)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.1)


# 학습 / 검증

def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    running_loss = 0.0
    running_corrects = 0
    total = 0

    for inputs, labels in loader:
        inputs = inputs.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(inputs)
        loss = criterion(outputs, labels)
        _, preds = torch.max(outputs, 1)

        loss.backward()
        optimizer.step()

        running_loss += loss.item() * inputs.size(0)
        running_corrects += torch.sum(preds == labels.data).item()
        total += inputs.size(0)

    epoch_loss = running_loss / total
    epoch_acc = running_corrects / total
    return epoch_loss, epoch_acc


def eval_one_epoch(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    running_corrects = 0
    total = 0

    with torch.no_grad():
        for inputs, labels in loader:
            inputs = inputs.to(device)
            labels = labels.to(device)

            outputs = model(inputs)
            loss = criterion(outputs, labels)
            _, preds = torch.max(outputs, 1)

            running_loss += loss.item() * inputs.size(0)
            running_corrects += torch.sum(preds == labels.data).item()
            total += inputs.size(0)

    epoch_loss = running_loss / total
    epoch_acc = running_corrects / total
    return epoch_loss, epoch_acc


best_model_wts = copy.deepcopy(model.state_dict())
best_val_acc = 0.0

history = {
    "train_loss": [],
    "train_acc": [],
    "val_loss": [],
    "val_acc": [],
}

print("\n===== Stage 1: Classifier만 학습 =====")
for epoch in range(num_epochs_stage1):
    since = time.time()

    train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion, device)
    val_loss, val_acc = eval_one_epoch(model, val_loader, criterion, device)

    scheduler.step()

    history["train_loss"].append(train_loss)
    history["train_acc"].append(train_acc)
    history["val_loss"].append(val_loss)
    history["val_acc"].append(val_acc)

    if val_acc > best_val_acc:
        best_val_acc = val_acc
        best_model_wts = copy.deepcopy(model.state_dict())

    time_elapsed = time.time() - since
    print(f"[Stage1][Epoch {epoch+1}/{num_epochs_stage1}] "
          f"{time_elapsed:.1f}s  "
          f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
          f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f}")

print("Best Val Acc after Stage1:", best_val_acc)
model.load_state_dict(best_model_wts)


for name, param in model.features.named_parameters():
    if "denseblock4" in name or "norm5" in name:
        param.requires_grad = True

params_to_update = [p for p in model.parameters() if p.requires_grad]
print("Trainable params (Stage2):", len(params_to_update))

optimizer = torch.optim.Adam(params_to_update, lr=1e-4)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.1)

best_model_wts_stage2 = copy.deepcopy(model.state_dict())
best_val_acc_stage2 = best_val_acc

print("\n===== Stage 2: Fine-tuning =====")
for epoch in range(num_epochs_stage2):
    since = time.time()

    train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion, device)
    val_loss, val_acc = eval_one_epoch(model, val_loader, criterion, device)

    scheduler.step()

    history["train_loss"].append(train_loss)
    history["train_acc"].append(train_acc)
    history["val_loss"].append(val_loss)
    history["val_acc"].append(val_acc)

    if val_acc > best_val_acc_stage2:
        best_val_acc_stage2 = val_acc
        best_model_wts_stage2 = copy.deepcopy(model.state_dict())

    time_elapsed = time.time() - since
    print(f"[Stage2][Epoch {epoch+1}/{num_epochs_stage2}] "
          f"{time_elapsed:.1f}s  "
          f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
          f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f}")

print("Best Val Acc after Stage2:", best_val_acc_stage2)
model.load_state_dict(best_model_wts_stage2)


# 성능 평가

test_loss, test_acc = eval_one_epoch(model, test_loader, criterion, device)
print(f"\n===== Test Result =====")
print(f"Test Loss: {test_loss:.4f} | Test Acc: {test_acc:.4f}")


# 모델 저장 & 학습 곡선 그리기

# 모델 저장
os.makedirs("checkpoints", exist_ok=True)
model_path = os.path.join("checkpoints", "densenet121_flowers_best.pth")
torch.save(model.state_dict(), model_path)
print(f"Best model saved to: {model_path}")


# 7-2. 학습/검증 정확도/손실 그래프 (간단 버전)
epochs_total = len(history["train_loss"])
epochs = range(1, epochs_total + 1)

plt.figure()
plt.plot(epochs, history["train_loss"], label="Train Loss")
plt.plot(epochs, history["val_loss"], label="Val Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.title("Train/Val Loss")
plt.savefig("loss_curve.png")
plt.close()

plt.figure()
plt.plot(epochs, history["train_acc"], label="Train Acc")
plt.plot(epochs, history["val_acc"], label="Val Acc")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.title("Train/Val Accuracy")
plt.savefig("acc_curve.png")
plt.close()

print("Saved loss_curve.png and acc_curve.png")

# ================================
# 8. 혼동 행렬 계산 & 저장
# ================================
print("Computing confusion matrix on test set...")

model.eval()
all_labels = []
all_preds = []

with torch.no_grad():
    for inputs, labels in test_loader:
        inputs = inputs.to(device)
        labels = labels.to(device)

        outputs = model(inputs)
        _, preds = torch.max(outputs, 1)

        all_labels.append(labels.cpu().numpy())
        all_preds.append(preds.cpu().numpy())

all_labels = np.concatenate(all_labels)
all_preds = np.concatenate(all_preds)

cm = confusion_matrix(all_labels, all_preds)
print("Confusion matrix:\n", cm)

disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)

plt.figure(figsize=(6, 6))
disp.plot(cmap="Blues", values_format="d")
plt.title("Confusion Matrix (Test Set)")
plt.tight_layout()
plt.savefig("confusion_matrix.png")
plt.close()

print("Saved confusion_matrix.png")
