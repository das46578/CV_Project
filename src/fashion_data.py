"""
fashion_data.py — 모델링 노트북들이 함께 쓰는 데이터 도구 모음

왜 노트북이 아니라 .py 파일에 두나?
  Windows에서 DataLoader가 여러 프로세스(num_workers > 0)로 이미지를 읽을 때,
  노트북 안에서 정의한 클래스는 다른 프로세스로 전달되지 못해 오류가 납니다.
  .py 파일에 두고 import 하면 이 문제가 없고, 이후 노트북(학습·평가)에서도 그대로 재사용할 수 있습니다.

이 파일을 수정했다면 노트북에서 Kernel → Restart 후 다시 import 하세요.
"""

import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

CLASS_NAMES = ["dress", "jacket", "pants", "skirt", "top"]   # target_id 0~4 순서


# ---------------------------------------------------------------------
# 재현성: 실행할 때마다 같은 결과가 나오도록 난수 고정
# ---------------------------------------------------------------------
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def seed_worker(worker_id):
    """
    DataLoader의 보조 프로세스(num_workers)마다 난수를 고정.
    이게 없으면 증강(무작위 반전·밝기)이 실행할 때마다 달라진다.
    DataLoader(..., worker_init_fn=seed_worker)로 넘겨 쓴다.
    """
    worker_seed = torch.initial_seed() % 2**32   # PyTorch가 워커마다 정해 준 시드에서 파생
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def make_generator(seed=42):
    """DataLoader가 데이터를 섞는 순서(shuffle)를 고정하기 위한 난수 생성기"""
    g = torch.Generator()
    g.manual_seed(seed)
    return g


def get_env_info():
    """실행 환경 정보 (README의 '실행 환경' 기록용)"""
    import platform
    import torchvision
    info = {
        "python": platform.python_version(),
        "os": platform.platform(),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "cuda_available": torch.cuda.is_available(),
    }
    if torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
        info["gpu_memory_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 1)
        info["cuda_version"] = torch.version.cuda
    return info


# ---------------------------------------------------------------------
# 전처리 ①: 비율 유지 Resize + 가장자리색 Padding (EDA 13장 결정)
# ---------------------------------------------------------------------
class ResizePadEdge:
    """
    긴 변을 size에 맞춰 비율을 유지한 채 줄이고,
    남는 공간을 '이미지 가장자리의 평균색'으로 채워 size × size 정사각형을 만든다.

    transforms.Compose 안에 넣어 쓰려면 '함수처럼 호출 가능한 객체'면 되므로
    __call__ 메서드를 정의한다. (PIL 이미지를 받아 PIL 이미지를 돌려줌)
    """

    def __init__(self, size=224, border=3):
        self.size = size
        self.border = border   # 가장자리 몇 픽셀로 배경색을 추정할지

    def edge_color(self, img):
        arr = np.asarray(img)                       # (세로, 가로, 3)
        k = self.border
        edges = np.concatenate([
            arr[:k].reshape(-1, 3), arr[-k:].reshape(-1, 3),        # 위·아래 k줄
            arr[:, :k].reshape(-1, 3), arr[:, -k:].reshape(-1, 3),  # 왼쪽·오른쪽 k칸
        ])
        return tuple(int(v) for v in edges.mean(axis=0))

    def __call__(self, img):
        img = img.convert("RGB")
        w, h = img.size
        scale = self.size / max(w, h)
        new_w, new_h = max(1, round(w * scale)), max(1, round(h * scale))

        fill = self.edge_color(img)                 # 줄이기 전 원본에서 배경색 추정
        img = img.resize((new_w, new_h), Image.BILINEAR)

        canvas = Image.new("RGB", (self.size, self.size), fill)
        canvas.paste(img, ((self.size - new_w) // 2, (self.size - new_h) // 2))
        return canvas

    def __repr__(self):   # print(transform) 했을 때 보기 좋게
        return f"ResizePadEdge(size={self.size})"


# ---------------------------------------------------------------------
# 개선 실험용 증강: 부분 보기 (06 노트북, VLM 분석 가설 1)
# ---------------------------------------------------------------------
class RandomPartialView:
    """
    확률 p로, 원본 이미지에서 일부 영역만 무작위 위치에서 잘라낸다.
    → 검출 모델이 옷의 '일부만' 잘라낸 이미지를 학습 때도 보여 주기 위한 증강
    (잘라낸 뒤 ResizePadEdge가 비율을 유지하며 224×224로 맞추므로, 옷 모양이 찌그러지지는 않음)

    axis="both"       : 가로·세로 각각 min_keep~100% 남김 (06 I1·I3)
    axis="horizontal" : 가로만 min_keep~100% 남기고 세로는 100% 유지 → 옷의 '길이' 정보를 지킴 (07 I7)
    """

    def __init__(self, p=0.5, min_keep=0.5, axis="both"):
        assert axis in ("both", "horizontal")
        self.p = p
        self.min_keep = min_keep
        self.axis = axis

    def __call__(self, img):
        if random.random() >= self.p:
            return img                                   # (1-p) 확률로 그대로 둠
        w, h = img.size
        keep_w = random.uniform(self.min_keep, 1.0)      # 가로로 남길 비율
        keep_h = random.uniform(self.min_keep, 1.0) if self.axis == "both" else 1.0   # 세로로 남길 비율
        cw, ch = max(1, int(w * keep_w)), max(1, int(h * keep_h))
        left = random.randint(0, w - cw)                 # 잘라낼 위치도 무작위
        top_ = random.randint(0, h - ch)
        return img.crop((left, top_, left + cw, top_ + ch))

    def __repr__(self):
        return f"RandomPartialView(p={self.p}, min_keep={self.min_keep}, axis={self.axis!r})"


# ---------------------------------------------------------------------
# 전처리 ②: Train / 평가용 transform 만들기
# ---------------------------------------------------------------------
def build_transforms(mean, std, train, size=224, partial_view=0.0, partial_min_keep=0.5, partial_axis="both"):
    """
    train=True  → 증강 포함 (Train 전용)
    train=False → 증강 없음 (Val / Test 용)
    partial_view > 0 이면 (Train일 때만) 부분 보기 증강을 그 확률로 추가 — 06 개선 실험용, 기본값 0이면 기존과 동일
    partial_axis: "both"(가로·세로) 또는 "horizontal"(가로만, 07 I7)

    순서: (부분 보기) → 크기 맞추기 → (증강) → 텐서로 변환 → 정규화
    """
    steps = []
    if train and partial_view > 0:
        steps.append(RandomPartialView(p=partial_view, min_keep=partial_min_keep, axis=partial_axis))
    steps.append(ResizePadEdge(size))

    if train:
        steps += [
            transforms.RandomHorizontalFlip(p=0.5),                  # 좌우 반전 (옷은 좌우 대칭에 가까움)
            transforms.ColorJitter(brightness=0.1, contrast=0.1),    # 밝기·대비를 ±10% 안에서 약하게 변화
        ]
        # 넣지 않은 증강과 이유
        #  - 상하 반전: 옷에는 위아래가 있어서 뒤집힌 옷은 현실에 없는 데이터
        #  - Random Crop: 옷의 '길이'(미니/맥시, 상의/원피스)가 핵심 구분 정보인데, 자르면 손상됨
        #  - 큰 회전: 회전하면 모서리에 빈 공간이 생기고, 상품 사진은 대부분 똑바로 서 있음
        #  - 색상(hue) 변화: 색은 클래스와 무관하지만, 이번 기본 실험에서는 변경 요인을 줄이기 위해 제외

    steps += [
        transforms.ToTensor(),                   # PIL(0~255, 세로×가로×채널) → 텐서(0~1, 채널×세로×가로)
        transforms.Normalize(mean=mean, std=std) # (값 - 평균) / 표준편차, 채널별로
    ]
    return transforms.Compose(steps)


# ---------------------------------------------------------------------
# Dataset: "i번째 데이터를 주세요" 하면 (이미지 텐서, 정답) 한 쌍을 돌려주는 객체
# ---------------------------------------------------------------------
class FashionDataset(Dataset):
    """
    PyTorch Dataset은 두 가지만 정의하면 된다.
      __len__     : 데이터가 몇 개인지
      __getitem__ : idx번째 데이터를 (입력, 정답)으로 돌려주기

    이미지는 미리 다 읽어 두지 않고, 요청이 올 때마다 파일에서 읽는다.
    (12,000장을 한꺼번에 메모리에 올리지 않기 위해)

    README 규칙: 모델 입력은 '이미지'만. 카테고리·하위분류·product_id·경로는 입력에 쓰지 않는다.
    → 여기서도 image_path(파일을 찾는 용도)와 target_id(정답)만 사용한다.
    """

    def __init__(self, frame, data_dir, transform=None):
        self.paths = frame["image_path"].tolist()
        self.labels = frame["target_id"].astype(int).tolist()
        self.data_dir = Path(data_dir)
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        with Image.open(self.data_dir / self.paths[idx]) as img:
            img = img.convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, self.labels[idx]


# ---------------------------------------------------------------------
# 편의 함수
# ---------------------------------------------------------------------
def load_metadata(csv_path):
    """정제된 메타데이터를 읽어 split별 DataFrame 딕셔너리로 반환"""
    df = pd.read_csv(csv_path)
    return {s: df[df["split"] == s].reset_index(drop=True) for s in ["train", "val", "test"]}


def load_norm_stats(json_path):
    with open(json_path) as f:
        return json.load(f)


# ---------------------------------------------------------------------
# 공통 평가 함수: Scratch와 Transfer를 '같은 기준'으로 비교하기 위해 학습 전에 고정
# ---------------------------------------------------------------------
def compute_metrics(y_true, y_pred):
    """
    정답(y_true)과 예측(y_pred) 리스트를 받아 평가 지표를 계산.

    반환값
      accuracy      : 전체 중 맞힌 비율
      macro_f1      : 클래스별 F1의 단순 평균 (★ 핵심 지표 — 모든 클래스를 똑같이 중요하게 봄)
      per_class     : 클래스별 precision / recall / f1 / support(정답 개수) 표
      confusion     : 혼동행렬 (행 = 실제 클래스, 열 = 예측 클래스)
    """
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

    labels = list(range(len(CLASS_NAMES)))
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    per_class = pd.DataFrame(
        {"precision": p, "recall": r, "f1": f, "support": s}, index=CLASS_NAMES
    ).round(4)

    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0),
        "per_class": per_class,
        "confusion": confusion_matrix(y_true, y_pred, labels=labels),
    }


def plot_confusion_matrix(cm, title="Confusion Matrix", normalize=True, ax=None):
    """
    혼동행렬 그리기. normalize=True면 각 행(실제 클래스)을 비율로 바꿔
    '실제 dress 중 몇 %를 무엇으로 예측했나'를 보여 준다 (대각선 = 클래스별 Recall).
    """
    import matplotlib.pyplot as plt
    import seaborn as sns

    data = cm / cm.sum(axis=1, keepdims=True).clip(min=1) if normalize else cm
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(data, annot=True, fmt=".2f" if normalize else "d", cmap="Blues",
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, ax=ax, vmin=0)
    ax.set_xlabel("예측 클래스")
    ax.set_ylabel("실제 클래스")
    ax.set_title(title)
    return ax


def denormalize(tensor, mean, std):
    """정규화된 텐서를 다시 0~1 이미지로 되돌림 (화면에 그려 보기 위한 용도)"""
    mean = torch.tensor(mean).view(3, 1, 1)   # (3,) → (3,1,1): 채널마다 세로·가로 전체에 적용되도록
    std = torch.tensor(std).view(3, 1, 1)
    return (tensor * std + mean).clamp(0, 1)  # clamp: 0~1 밖으로 나간 값은 잘라냄
