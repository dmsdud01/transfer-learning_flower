import os
import glob
import shutil

import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image


# =============================
# 1. 기본 설정
# =============================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CKPT_PATH = os.path.join(BASE_DIR, "checkpoints", "densenet121_flowers_best.pth")

# ▶ 분류할 이미지들이 들어있는 폴더 (원하는 대로 바꿔도 됨)
SRC_DIR = os.path.join(BASE_DIR, "infer_images")

# ▶ 분류된 결과를 저장할 폴더 (원하는 경로로 변경 가능)
OUT_DIR = os.path.join(BASE_DIR, "sorted_outputs")

# 학습 때 사용한 클래스 순서와 동일해야 함
class_names = ["daisy", "dandelion", "rose", "sunflower", "tulip"]
num_classes = len(class_names)

# ImageNet 통계로 정규화 (train/val/test와 동일)
mean = [0.485, 0.456, 0.406]
std  = [0.229, 0.224, 0.225]

transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean, std),
])


# =============================
# 2. DenseNet121 로드 함수
# =============================
def get_densenet121(num_classes: int):
    try:
        from torchvision.models import DenseNet121_Weights
        weights = DenseNet121_Weights.IMAGENET1K_V1
        model = models.densenet121(weights=weights)
    except Exception:
        model = models.densenet121(pretrained=True)

    in_features = model.classifier.in_features
    model.classifier = nn.Linear(in_features, num_classes)
    return model


# =============================
# 3. 모델 불러오기
# =============================
model = get_densenet121(num_classes)
state_dict = torch.load(CKPT_PATH, map_location=device)
model.load_state_dict(state_dict)
model = model.to(device)
model.eval()

print(f"Loaded model from: {CKPT_PATH}")
print("Classes:", class_names)


# =============================
# 4. 단일 이미지 예측 함수
# =============================
@torch.no_grad()
def predict_image(img_path: str):
    img = Image.open(img_path).convert("RGB")
    x = transform(img).unsqueeze(0).to(device)  # (1,3,224,224)

    outputs = model(x)
    probs = torch.softmax(outputs, dim=1)[0]
    conf, pred_idx = torch.max(probs, dim=0)

    pred_class = class_names[pred_idx.item()]
    confidence = conf.item()
    return pred_class, confidence


# =============================
# 5. 폴더 안 이미지들을 예측하고 폴더로 분류
# =============================
def main():
    exts = ["*.jpg", "*.jpeg", "*.png", "*.bmp"]
    img_paths = []
    for ext in exts:
        img_paths.extend(glob.glob(os.path.join(SRC_DIR, ext)))

    if not img_paths:
        print(f"No images found in: {SRC_DIR}")
        print("SRC_DIR 경로를 확인하고, 분류할 이미지를 넣어주세요.")
        return

    print(f"Found {len(img_paths)} images in {SRC_DIR}")
    os.makedirs(OUT_DIR, exist_ok=True)

    for cls in class_names:
        os.makedirs(os.path.join(OUT_DIR, cls), exist_ok=True)

    for path in sorted(img_paths):
        fname = os.path.basename(path)

        pred_class, conf = predict_image(path)
        dest_dir = os.path.join(OUT_DIR, pred_class)
        dest_path = os.path.join(dest_dir, fname)

        # ⚠️ copy2 → 원본을 그대로 두고 복사
        # 원본을 옮기고 싶으면 shutil.move 로 바꿔도 됨
        shutil.copy2(path, dest_path)

        print(f"[{fname}] → {pred_class:10s}  ({conf*100:5.1f}%)  ->  {dest_path}")

    print("\nDone. 분류된 이미지는 다음 폴더에 저장되었습니다:")
    print(OUT_DIR)


if __name__ == "__main__":
    main()
