import os
import random
import shutil

# 재현성을 위해
random.seed(42)

# 현재 파일 기준 경로
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")

# 현재 dataset 안에 있는 클래스 폴더 이름들
classes = ["daisy", "dandelion", "rose", "sunflower", "tulip"]

# 비율 설정 (70 / 15 / 15)
train_ratio = 0.7
val_ratio = 0.15
test_ratio = 0.15

# train/val/test 폴더 및 클래스 폴더 생성
for split in ["train", "val", "test"]:
    split_dir = os.path.join(DATASET_DIR, split)
    os.makedirs(split_dir, exist_ok=True)
    for cls in classes:
        os.makedirs(os.path.join(split_dir, cls), exist_ok=True)

for cls in classes:
    cls_dir = os.path.join(DATASET_DIR, cls)
    if not os.path.isdir(cls_dir):
        print(f"Warning: {cls_dir} is not a directory, skip.")
        continue

    # 해당 클래스의 전체 파일 목록
    files = [f for f in os.listdir(cls_dir)
             if os.path.isfile(os.path.join(cls_dir, f))]
    random.shuffle(files)

    n_total = len(files)
    n_train = int(n_total * train_ratio)
    n_val = int(n_total * val_ratio)
    n_test = n_total - n_train - n_val

    train_files = files[:n_train]
    val_files   = files[n_train:n_train + n_val]
    test_files  = files[n_train + n_val:]

    print(f"{cls}: total={n_total}, train={len(train_files)}, "
          f"val={len(val_files)}, test={len(test_files)}")

    def move_files(file_list, dest_split):
        dest_dir = os.path.join(DATASET_DIR, dest_split, cls)
        for fname in file_list:
            src_path = os.path.join(cls_dir, fname)
            dst_path = os.path.join(dest_dir, fname)
            shutil.move(src_path, dst_path)

    move_files(train_files, "train")
    move_files(val_files, "val")
    move_files(test_files, "test")

print("Done! dataset/train, dataset/val, dataset/test 로 분할 완료.")
