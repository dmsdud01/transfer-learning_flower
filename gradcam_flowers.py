import os
import random

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms, datasets

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


# ================================
# 1. 설정
# ================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "dataset")
CKPT_PATH = os.path.join(BASE_DIR, "checkpoints", "densenet121_flowers_best.pth")

mean = [0.485, 0.456, 0.406]
std  = [0.229, 0.224, 0.225]

# test용 transform (학습 때 val/test와 동일)
test_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean, std),
])


# ================================
# 2. DenseNet121 로드 함수 (train 코드와 동일)
# ================================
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


# ================================
# 3. Grad-CAM 클래스
# ================================
class GradCAM:
    def __init__(self, model, target_layer):
        """
        backward hook을 사용하지 않고,
        torch.autograd.grad로 target에 대한 activations의 gradient를 직접 구하는 버전.
        """
        self.model = model
        self.model.eval()

        self.target_layer = target_layer
        self.activations = None  # forward에서 저장할 feature map

        # forward hook: feature map 저장 (detach 안 함! 그래프 유지)
        def forward_hook(module, input, output):
            # output: (N, C, H, W)
            self.activations = output

        self.target_layer.register_forward_hook(forward_hook)

    def generate(self, input_tensor, class_idx=None):
        """
        input_tensor: (1, C, H, W)
        class_idx: Grad-CAM을 볼 클래스 index (None이면 예측 클래스)
        """
        # gradient 초기화
        self.model.zero_grad()

        # 순전파
        output = self.model(input_tensor)  # (1, num_classes)

        if class_idx is None:
            class_idx = output.argmax(dim=1).item()

        # 해당 클래스 스칼라 값
        target = output[0, class_idx]

        # activations는 forward hook에서 저장된 상태여야 함
        if self.activations is None:
            raise RuntimeError("Forward hook did not capture activations.")

        # target에 대한 activations의 gradient 계산
        grads = torch.autograd.grad(
            outputs=target,
            inputs=self.activations,
            retain_graph=False,
            create_graph=False
        )[0]  # (1, C, H, W)

        # 배치 차원 제거
        activs = self.activations[0]   # (C, H, W)
        grads = grads[0]               # (C, H, W)

        # 채널별 평균 gradient = 채널 가중치
        weights = grads.mean(dim=(1, 2))  # (C,)

        # 가중합으로 CAM 생성
        cam = torch.zeros_like(activs[0])
        for i, w in enumerate(weights):
            cam += w * activs[i]

        cam = torch.relu(cam)

        # 0~1 정규화
        cam -= cam.min()
        if cam.max() > 0:
            cam /= cam.max()

        cam = cam.detach().cpu().numpy()  # (H, W), 0~1
        return cam, class_idx



# ================================
# 4. 유틸: 텐서를 이미지로 되돌리기
# ================================
def tensor_to_numpy_image(tensor):
    """
    normalize 된 tensor(C,H,W)를 0~1 범위 RGB numpy로 되돌리기
    """
    tensor = tensor.cpu().clone()
    for t, m, s in zip(tensor, mean, std):
        t.mul_(s).add_(m)
    tensor = torch.clamp(tensor, 0, 1)
    img = tensor.permute(1, 2, 0).numpy()  # (H, W, C)
    return img


# ================================
# 5. main: 테스트 이미지 몇 장에 대해 Grad-CAM 생성
# ================================
def main():
    # test dataset (class_names 얻기용)
    test_dataset = datasets.ImageFolder(os.path.join(DATA_DIR, "test"), transform=test_transform)
    class_names = test_dataset.classes
    num_classes = len(class_names)
    print("Classes:", class_names)

    # 모델 로드
    model = get_densenet121(num_classes)
    state_dict = torch.load(CKPT_PATH, map_location=device)
    model.load_state_dict(state_dict)
    model = model.to(device)
    print("Loaded model from:", CKPT_PATH)

    # Grad-CAM에서 쓸 target layer (DenseNet의 마지막 norm5를 타겟으로 사용)
    target_layer = model.features.norm5
    gradcam = GradCAM(model, target_layer)

    # 각 클래스마다 테스트 이미지 하나씩 뽑아서 Grad-CAM 만들어보기
    os.makedirs(os.path.join(BASE_DIR, "gradcam_outputs"), exist_ok=True)

    # class별로 첫 번째 샘플 하나씩 골라보기
    samples_per_class = {}

    for path, label in test_dataset.samples:
        cls_name = class_names[label]
        if cls_name not in samples_per_class:
            samples_per_class[cls_name] = path

        if len(samples_per_class) == num_classes:
            break

    print("Selected samples:", samples_per_class)

    for cls_name, img_path in samples_per_class.items():
        print(f"Processing {cls_name}: {img_path}")
        # 이미지 로드
        pil_img = Image.open(img_path).convert("RGB")
        input_tensor = test_transform(pil_img).unsqueeze(0).to(device)

        # Grad-CAM 생성
        cam, pred_idx = gradcam.generate(input_tensor)
        pred_class = class_names[pred_idx]
        print(f"Predicted class: {pred_class}")

        # 시각화용 원본 이미지 (denorm)
        orig_img = tensor_to_numpy_image(test_transform(pil_img))

        # CAM을 원본 크기에 맞게 resize
        cam_resized = Image.fromarray((cam * 255).astype(np.uint8)).resize(
            (orig_img.shape[1], orig_img.shape[0]), resample=Image.BILINEAR
        )
        cam_resized = np.array(cam_resized) / 255.0  # 다시 0~1

        # heatmap 오버레이
        plt.figure(figsize=(8, 4))

        plt.subplot(1, 2, 1)
        plt.imshow(orig_img)
        plt.axis("off")
        plt.title(f"Original ({cls_name})")

        plt.subplot(1, 2, 2)
        plt.imshow(orig_img)
        plt.imshow(cam_resized, cmap="jet", alpha=0.5)
        plt.axis("off")
        plt.title(f"Grad-CAM (pred: {pred_class})")

        out_path = os.path.join(BASE_DIR, "gradcam_outputs", f"gradcam_{cls_name}.png")
        plt.tight_layout()
        plt.savefig(out_path)
        plt.close()

        print("Saved:", out_path)


if __name__ == "__main__":
    main()
