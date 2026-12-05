"""
train_utils.py — Scratch / Transfer 노트북이 함께 쓰는 학습·평가 도구

두 학습 방식을 '같은 학습 루프, 같은 평가 함수'로 돌려야 공정하게 비교할 수 있으므로
학습 코드를 한 곳에 모아 둔다. (이 파일을 고치면 노트북 커널을 재시작할 것)
"""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision.models import ResNet18_Weights, resnet18

import fashion_data as fd


# ---------------------------------------------------------------------
# 모델 만들기
# ---------------------------------------------------------------------
def build_resnet18(num_classes=5, pretrained=False, strategy="full"):
    """
    pretrained=False → Scratch: 가중치를 무작위로 초기화한 ResNet18
    pretrained=True  → Transfer: ImageNet으로 사전학습된 가중치를 불러온 ResNet18

    strategy (Transfer일 때 어디까지 학습할지)
      "full"               : 전체 레이어 학습 (Scratch는 항상 이것)
      "partial"            : 마지막 블록(layer4) + 출력층만 학습
      "feature_extraction" : 출력층만 학습, 나머지는 고정
    """
    weights = ResNet18_Weights.DEFAULT if pretrained else None
    model = resnet18(weights=weights)

    # ResNet18의 마지막 출력층(fc)은 ImageNet 1000개 클래스용 → 우리 5개 클래스용으로 교체
    #   in_features(512) = 앞 레이어들이 뽑아낸 특징 벡터의 길이
    model.fc = nn.Linear(model.fc.in_features, num_classes)

    model.frozen_modules = []                  # 고정한 부분 목록 (학습 중 BatchNorm 통계도 고정하기 위해 기억)
    if strategy != "full":
        for p in model.parameters():           # 일단 전부 고정(학습 안 함)
            p.requires_grad = False
        if strategy == "feature_extraction":
            trainable = [model.fc]
            model.frozen_modules = [model.conv1, model.bn1, model.layer1, model.layer2, model.layer3, model.layer4]
        elif strategy == "partial":
            trainable = [model.layer4, model.fc]
            model.frozen_modules = [model.conv1, model.bn1, model.layer1, model.layer2, model.layer3]
        else:
            raise ValueError(f"알 수 없는 strategy: {strategy}")
        for module in trainable:               # 학습할 부분만 다시 풀기
            for p in module.parameters():
                p.requires_grad = True
    return model


class SubToParent(nn.Module):
    """
    하위분류(예: 31개)로 학습하고, 평가할 때는 상위 클래스(5개)로 합쳐 주는 모델 껍데기 (07 개선 실험 I11)
      - 학습 모드(model.train()) : 하위분류 점수(logits) 그대로 → 하위분류 정답으로 CrossEntropy 학습
      - 평가 모드(model.eval())  : 하위분류 확률을 상위 클래스별로 더한 뒤 log를 취해 반환
        → softmax를 다시 씌우면 정확히 '상위 클래스 확률'이 되므로, 기존 evaluate()·Val Macro F1(5클래스)을 그대로 쓸 수 있다
    sub_to_parent: 길이 = 하위분류 수, 값 = 그 하위분류의 상위 클래스 번호
    """

    def __init__(self, base, sub_to_parent, num_parents=5):
        super().__init__()
        self.base = base
        M = torch.zeros(len(sub_to_parent), num_parents)
        M[torch.arange(len(sub_to_parent)), torch.as_tensor(sub_to_parent)] = 1.0
        self.register_buffer("M", M)                  # (하위분류 수, 5) 0/1 행렬: 어느 상위 클래스에 속하는지
        self.frozen_modules = getattr(base, "frozen_modules", [])

    def forward(self, x):
        z = self.base(x)
        if self.training:
            return z
        with torch.autocast(device_type=z.device.type, enabled=False):   # 작은 확률이 16비트에서 0이 되지 않게 32비트로
            p = torch.softmax(z.float(), dim=1) @ self.M                   # 상위 클래스 확률 = 하위분류 확률의 합
        return torch.log(p.clamp_min(1e-12))


class MultiTaskResNet18(nn.Module):
    """
    ResNet18 백본 하나에 출력층 2개 (08 개선 실험 I12 — Multi-task Learning)
      head_main : 상위 클래스 5개  ← 최종 예측은 이것만 사용
      head_sub  : 하위분류 31개    ← 학습 때 보조 목표로만 사용
    학습 모드: [main 5개 | sub 31개]를 이어 붙인 점수(36개)를 반환 → MultiTaskLoss가 나눠서 손실 계산
    평가 모드: main 5개 점수만 반환 → 기존 evaluate()·Val Macro F1(5클래스)을 그대로 사용
    """

    def __init__(self, num_classes=5, num_sub=31, pretrained=True):
        super().__init__()
        base = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
        feat = base.fc.in_features                  # 512
        base.fc = nn.Identity()                     # 백본은 512차원 특징까지만
        self.backbone = base
        self.head_main = nn.Linear(feat, num_classes)
        self.head_sub = nn.Linear(feat, num_sub)
        self.num_classes = num_classes
        self.frozen_modules = []

    def forward(self, x):
        f = self.backbone(x)
        main = self.head_main(f)
        if self.training:
            return torch.cat([main, self.head_sub(f)], dim=1)
        return main


class MultiTaskLoss(nn.Module):
    """
    Loss = CE(main, 상위 클래스) + λ × CE(sub, 하위분류)
    학습 정답은 '하위분류 번호' 하나만 받는다 (하위분류를 알면 상위 클래스도 정해지므로 sub_to_parent로 변환).
    """

    def __init__(self, sub_to_parent, lam=0.3, num_classes=5):
        super().__init__()
        self.register_buffer("s2p", torch.as_tensor(sub_to_parent, dtype=torch.long))
        self.lam = lam
        self.k = num_classes
        self.ce = nn.CrossEntropyLoss()

    def forward(self, logits, sub_labels):
        parent = self.s2p.to(sub_labels.device)[sub_labels]
        main, sub = logits[:, :self.k].float(), logits[:, self.k:].float()
        return self.ce(main, parent) + self.lam * self.ce(sub, sub_labels)

    def n_correct(self, logits, sub_labels):
        """학습 로그의 train acc = 상위 클래스(main head) 기준 정확도"""
        parent = self.s2p.to(sub_labels.device)[sub_labels]
        return (logits[:, :self.k].argmax(dim=1) == parent).sum().item()


def count_params(model):
    """전체 / 학습되는 파라미터 수"""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def make_loaders(splits, data_dir, tfs, batch_size=64, num_workers=4, seed=42):
    """train/val/test DataLoader를 한 번에 만들기 (tfs = {"train": ..., "eval": ...})"""
    pin = torch.cuda.is_available()
    loaders = {}
    for split in ["train", "val", "test"]:
        ds = fd.FashionDataset(splits[split], data_dir, transform=tfs["train" if split == "train" else "eval"])
        loaders[split] = DataLoader(
            ds, batch_size=batch_size, shuffle=(split == "train"),
            num_workers=num_workers, pin_memory=pin,
            worker_init_fn=fd.seed_worker,
            generator=fd.make_generator(seed) if split == "train" else None,
        )
    return loaders


# ---------------------------------------------------------------------
# 학습 1 epoch / 평가
# ---------------------------------------------------------------------
def train_one_epoch(model, loader, criterion, optimizer, device, scaler=None):
    """
    Train 데이터를 한 바퀴 돌며 가중치를 업데이트한다.
    배치마다 4단계:
      ① forward  : 이미지를 모델에 넣어 예측값(logits) 계산
      ② loss     : 예측과 정답의 차이(손실) 계산
      ③ backward : 손실을 줄이려면 각 가중치를 어느 방향으로 바꿔야 하는지(기울기) 계산
      ④ step     : optimizer가 기울기를 보고 가중치를 조금 수정
    """
    model.train()                                  # 학습 모드 (BatchNorm 등이 학습용으로 동작)
    # 고정한 부분은 BatchNorm 통계(평균·분산)도 사전학습 값 그대로 두기 위해 평가 모드로 유지
    # (requires_grad=False만으로는 BatchNorm의 이동 평균이 계속 바뀌기 때문)
    for m in getattr(model, "frozen_modules", []):
        m.eval()
    total_loss, correct, n = 0.0, 0, 0
    use_amp = scaler is not None

    for images, labels in loader:
        images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)      # 이전 배치의 기울기 지우기

        # autocast: 일부 계산을 16비트로 해서 GPU 학습을 빠르게 (혼합 정밀도, AMP)
        with torch.autocast(device_type=device.type, enabled=use_amp):
            logits = model(images)                 # ① forward  → (배치, 5)
            loss = criterion(logits, labels)       # ② loss

        if use_amp:
            scaler.scale(loss).backward()          # ③ backward (16비트에서 값이 사라지지 않게 크기를 키워서)
            scaler.step(optimizer)                 # ④ step
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        total_loss += loss.item() * len(labels)    # 배치 평균 손실 × 배치 크기 = 배치 손실 합
        if hasattr(criterion, "n_correct"):        # Multi-task: 상위 클래스 기준으로 정확도 계산
            correct += criterion.n_correct(logits, labels)
        else:
            correct += (logits.argmax(dim=1) == labels).sum().item()   # 가장 점수가 높은 클래스 = 예측
        n += len(labels)

    return total_loss / n, correct / n


@torch.no_grad()                                    # 평가 때는 기울기 계산 안 함 (빠르고 메모리 절약)
def evaluate(model, loader, criterion, device):
    """가중치를 바꾸지 않고 손실과 예측만 계산. (손실, 정답 배열, 예측 배열, 확률 배열) 반환"""
    model.eval()                                   # 평가 모드 (BatchNorm이 학습 때 쌓은 통계 사용)
    total_loss, n = 0.0, 0
    y_true, y_pred, y_prob = [], [], []

    for images, labels in loader:
        images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, enabled=(device.type == "cuda")):
            logits = model(images)
            loss = criterion(logits, labels)
        total_loss += loss.item() * len(labels)
        n += len(labels)
        probs = torch.softmax(logits.float(), dim=1)   # 점수 → 확률(합이 1)
        y_true.append(labels.cpu().numpy())
        y_pred.append(probs.argmax(dim=1).cpu().numpy())
        y_prob.append(probs.cpu().numpy())

    return total_loss / n, np.concatenate(y_true), np.concatenate(y_pred), np.concatenate(y_prob)


# ---------------------------------------------------------------------
# Focal Loss (07 개선 실험 I8)
# ---------------------------------------------------------------------
class FocalLoss(nn.Module):
    """
    쉽게 맞히는 이미지(정답 확률 p가 높음)의 손실을 (1-p)^gamma 만큼 줄여,
    어려운 이미지가 학습에 더 큰 비중을 차지하게 만드는 손실 함수.
      gamma=0 이면 일반 CrossEntropy와 같음. 보통 gamma=2를 많이 씀.
    """

    def __init__(self, gamma=2.0):
        super().__init__()
        self.gamma = gamma

    def forward(self, logits, target):
        logp = torch.log_softmax(logits.float(), dim=1)            # AMP에서도 안정적으로 float32로 계산
        logp_t = logp.gather(1, target.unsqueeze(1)).squeeze(1)    # 정답 클래스의 log 확률
        p_t = logp_t.exp()
        return (-(1 - p_t) ** self.gamma * logp_t).mean()


def build_criterion(config):
    """config에 따라 학습용 손실 함수 선택 (기본 = 기존과 동일한 CrossEntropy)"""
    if config.get("loss", "ce") == "focal":
        return FocalLoss(gamma=config.get("focal_gamma", 2.0))
    if config.get("loss", "ce") == "multitask":
        return MultiTaskLoss(config["sub_to_parent"], lam=config.get("multitask_lambda", 0.3))
    return nn.CrossEntropyLoss(label_smoothing=config.get("label_smoothing", 0.0))


# ---------------------------------------------------------------------
# 전체 학습 루프
# ---------------------------------------------------------------------
def fit(model, loaders, optimizer, config, run_dir, scheduler=None, device=None):
    """
    여러 epoch 동안 학습하며 매 epoch마다 Val로 평가하고 기록한다.
      - Val Macro F1이 가장 좋았던 시점의 가중치를 best.pt로 저장 (최종 모델 후보)
      - early_stopping_patience epoch 동안 Val Macro F1이 좋아지지 않으면 조기 종료
      - epoch별 기록(history.csv)과 요약(summary.json)을 run_dir에 저장
    """
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    model.to(device)

    # 다중 분류의 기본 손실 함수 (정답 클래스 확률이 낮을수록 손실 큼)
    # label_smoothing > 0 이면 정답을 100%가 아니라 (1 - 값)으로 부드럽게 가르침 (06 개선 실험용, 기본 0 = 기존과 동일)
    # loss="focal"이면 Focal Loss (07 개선 실험용)
    criterion = build_criterion(config)
    eval_criterion = nn.CrossEntropyLoss()   # Val Loss는 실험끼리 비교할 수 있도록 항상 같은 기준으로 계산
    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None

    epochs = config["epochs"]
    patience = config.get("early_stopping_patience")
    best_f1, best_epoch, wait = -1.0, 0, 0
    history = []
    start_all = time.time()

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        train_loss, train_acc = train_one_epoch(model, loaders["train"], criterion, optimizer, device, scaler)
        val_loss, y_true, y_pred, _ = evaluate(model, loaders["val"], eval_criterion, device)
        if device.type == "cuda":
            torch.cuda.synchronize()       # GPU 작업이 끝날 때까지 기다린 뒤 시간 측정
        epoch_time = time.time() - t0

        m = fd.compute_metrics(y_true, y_pred)
        lr = optimizer.param_groups[0]["lr"]
        history.append({
            "epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
            "train_acc": train_acc, "val_acc": m["accuracy"], "val_macro_f1": m["macro_f1"],
            "lr": lr, "epoch_time_sec": epoch_time,
        })

        improved = m["macro_f1"] > best_f1
        if improved:
            best_f1, best_epoch, wait = m["macro_f1"], epoch, 0
            torch.save(model.state_dict(), run_dir / "best.pt")
        else:
            wait += 1

        print(f"[{epoch:2d}/{epochs}] train loss {train_loss:.4f} acc {train_acc:.3f} | "
              f"val loss {val_loss:.4f} acc {m['accuracy']:.3f} F1 {m['macro_f1']:.3f} | "
              f"{epoch_time:.1f}s{'  ★best' if improved else ''}")

        if scheduler is not None:
            scheduler.step()
        if patience and wait >= patience:
            print(f"→ {patience} epoch 동안 Val Macro F1 개선 없음: 조기 종료")
            break

    total_time = time.time() - start_all
    hist = pd.DataFrame(history)
    hist.to_csv(run_dir / "history.csv", index=False)

    total_params, trainable_params = count_params(model)
    summary = {
        "run": run_dir.name,
        "config": config,
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_f1,
        "best_val_acc": float(hist.loc[hist["epoch"] == best_epoch, "val_acc"].iloc[0]),
        "epochs_run": len(hist),
        "total_time_sec": total_time,
        "mean_epoch_time_sec": float(hist["epoch_time_sec"].mean()),
        "total_params": total_params,
        "trainable_params": trainable_params,
        "environment": fd.get_env_info(),
    }
    with open(run_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"\n완료: {len(hist)} epoch, 총 {total_time / 60:.1f}분 | best epoch {best_epoch}, Val Macro F1 {best_f1:.4f}")
    return hist, summary


# ---------------------------------------------------------------------
# 저장된 최고 모델 평가 (Scratch / Transfer 공통)
# ---------------------------------------------------------------------
def evaluate_checkpoint(run_dir, loader, frame, device, title="", show=True, model=None):
    """
    run_dir/best.pt를 불러 loader(보통 Val)로 평가하고,
    클래스별 지표·혼동행렬을 보여 준 뒤 예측 결과를 run_dir/val_predictions.csv로 저장.
    (가중치 구조는 Scratch·Transfer가 같으므로 pretrained=False로 틀만 만들고 가중치를 덮어씀)
    """
    import matplotlib.pyplot as plt

    run_dir = Path(run_dir)
    if model is None:                       # 기본: 5클래스 ResNet18 (model을 주면 그 구조에 가중치를 덮어씀, 예: SubToParent)
        model = build_resnet18(num_classes=len(fd.CLASS_NAMES), pretrained=False)
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location=device))
    model.to(device)

    _, y_true, y_pred, y_prob = evaluate(model, loader, nn.CrossEntropyLoss(), device)
    m = fd.compute_metrics(y_true, y_pred)

    if show:
        from IPython.display import display
        print(f"[{title}] Val Accuracy {m['accuracy']:.4f} | Val Macro F1 {m['macro_f1']:.4f}")
        display(m["per_class"])
        fig, axes = plt.subplots(1, 2, figsize=(13, 5))
        fd.plot_confusion_matrix(m["confusion"], title=f"{title} — 개수", normalize=False, ax=axes[0])
        fd.plot_confusion_matrix(m["confusion"], title=f"{title} — 비율 (대각선 = Recall)", ax=axes[1])
        plt.tight_layout()
        plt.show()

    pred_df = frame[["image_id", "image_path", "category", "subcategory", "target_id"]].copy()
    pred_df["pred_id"] = y_pred
    pred_df["pred_class"] = [fd.CLASS_NAMES[i] for i in y_pred]
    pred_df["correct"] = pred_df["target_id"] == pred_df["pred_id"]
    pred_df["confidence"] = y_prob.max(axis=1)
    for i, c in enumerate(fd.CLASS_NAMES):
        pred_df[f"prob_{c}"] = y_prob[:, i]
    pred_df.to_csv(run_dir / "val_predictions.csv", index=False)
    return m, pred_df


def top_confusions(cm, k=5):
    """가장 많이 헷갈린 (실제 → 예측) 조합 k개"""
    rows = [(fd.CLASS_NAMES[i], fd.CLASS_NAMES[j], int(cm[i, j]))
            for i in range(len(cm)) for j in range(len(cm)) if i != j]
    return pd.DataFrame(rows, columns=["실제", "예측", "개수"]).nlargest(k, "개수").reset_index(drop=True)


# ---------------------------------------------------------------------
# 학습 곡선
# ---------------------------------------------------------------------
def plot_history(hist, title=""):
    """왼쪽: Train/Val Loss, 오른쪽: Val Accuracy·Macro F1 (+ Train Accuracy)"""
    import matplotlib.pyplot as plt

    best = hist.loc[hist["val_macro_f1"].idxmax()]
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))

    axes[0].plot(hist["epoch"], hist["train_loss"], marker="o", ms=3, label="Train Loss")
    axes[0].plot(hist["epoch"], hist["val_loss"], marker="o", ms=3, label="Val Loss")
    axes[0].set_title("Loss")

    axes[1].plot(hist["epoch"], hist["train_acc"], marker="o", ms=3, label="Train Accuracy", alpha=0.6)
    axes[1].plot(hist["epoch"], hist["val_acc"], marker="o", ms=3, label="Val Accuracy")
    axes[1].plot(hist["epoch"], hist["val_macro_f1"], marker="o", ms=3, label="Val Macro F1")
    axes[1].set_title("Accuracy / Macro F1")

    for ax in axes:
        ax.axvline(best["epoch"], color="gray", ls="--", lw=1, label=f'best epoch {int(best["epoch"])}')
        ax.set_xlabel("Epoch")
        ax.legend()
        ax.grid(alpha=0.3)
    plt.suptitle(title)
    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------------------
# 실험 한 번 돌리기 (02·03·06·07·08·11 노트북이 함께 씀)
# ---------------------------------------------------------------------
def make_optimizer(model, config):
    """학습할 파라미터(requires_grad=True)만 넘김. optimizer="adamw"면 AdamW, 아니면 Adam"""
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW if config.get("optimizer", "adam") == "adamw" else torch.optim.Adam
    return opt(params, lr=config["lr"], weight_decay=config["weight_decay"])


def train_run(config, loaders, run_dir, device=None, model=None, pretrained=True, verbose=True):
    """
    config대로 모델을 만들어 학습하고 run_dir에 저장 (hist, summary 반환)
      - model을 주지 않으면 ResNet18(5클래스, config["strategy"])을 새로 만듦
        (Scratch는 pretrained=False, SubToParent·Multi-task는 model=을 직접 넘김)
      - config["scheduler"] == "cosine"이면 코사인 학습률, 아니면 고정 학습률
    """
    fd.set_seed(config["seed"])                       # 실험마다 같은 출발점
    if model is None:
        model = build_resnet18(num_classes=len(fd.CLASS_NAMES), pretrained=pretrained,
                               strategy=config.get("strategy", "full"))
    optimizer = make_optimizer(model, config)
    scheduler = (torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config["epochs"])
                 if config.get("scheduler") == "cosine" else None)
    if verbose:
        total, trainable = count_params(model)
        print(f"[{Path(run_dir).name}] 학습 파라미터 {trainable:,} / {total:,}")
    return fit(model, loaders, optimizer, config, run_dir, scheduler=scheduler, device=device)


def run_if_needed(name, config, loaders, exp_dir, device=None, model=None, pretrained=True, force=False, plot=True):
    """
    exp_dir/name/best.pt가 이미 있으면 학습을 건너뜀 (force=True면 다시 학습)
    (best.pt만 있고 summary.json이 없으면 학습이 중간에 끊긴 것으로 보고 다시 학습)
      - loaders: 로더 dict, 또는 로더 dict를 돌려주는 함수 (건너뛸 때는 만들지 않아 시간 절약)
      - model:   모델, 또는 모델을 돌려주는 함수
    반환: (hist, summary) — 건너뛴 경우에도 저장된 history.csv·summary.json을 읽어 돌려줌
    plot: 새로 학습했을 때 학습 곡선을 그릴지
    """
    run_dir = Path(exp_dir) / name
    if (run_dir / "best.pt").exists() and not (run_dir / "summary.json").exists():
        print(f"[주의] {name} — best.pt는 있지만 summary.json이 없음 (학습이 중간에 끊김) → 다시 학습")
        force = True
    if (run_dir / "best.pt").exists() and not force:
        print(f"[건너뜀] {name} — 이미 학습됨 (저장된 기록을 불러옴)")
        hist = pd.read_csv(run_dir / "history.csv")
        summary = json.load(open(run_dir / "summary.json", encoding="utf-8"))
        return hist, summary
    loaders = loaders() if callable(loaders) else loaders
    if callable(model) and not isinstance(model, nn.Module):
        model = model()
    hist, summary = train_run(config, loaders, run_dir, device=device, model=model, pretrained=pretrained)
    if plot:
        plot_history(hist, name)
    return hist, summary


def variant(base, change, note):
    """base 설정에서 change만 바꾼 새 설정 (+ 무엇이 바뀌었는지 출력)"""
    cfg = dict(base)
    cfg.update(change)
    cfg["tuning_change"] = note
    print("변경:", {k: (base.get(k), cfg[k]) for k in change})
    return cfg


def subclass_info(train_frame):
    """
    하위분류 번호표 (07 I11, 08 I12에서 사용)
      SUBS          : 하위분류 이름 목록 (상위 클래스 순서 → 이름 순)
      SUB_ID        : 이름 → 번호
      SUB_TO_PARENT : 하위분류 번호 → 상위 클래스 번호
    """
    subs = (train_frame[["category", "subcategory"]].drop_duplicates()
            .assign(order=lambda d: d["category"].map(fd.CLASS_NAMES.index))
            .sort_values(["order", "subcategory"])["subcategory"].tolist())
    sub_id = {s: i for i, s in enumerate(subs)}
    parent_of = train_frame.drop_duplicates("subcategory").set_index("subcategory")["category"]
    sub_to_parent = [fd.CLASS_NAMES.index(parent_of[s]) for s in subs]
    return subs, sub_id, sub_to_parent


def with_sub_targets(splits, sub_id):
    """Train 정답만 하위분류 번호로 바꾼 splits 복사본 (Val·Test는 5클래스 정답 그대로)"""
    out = {k: v.copy() for k, v in splits.items()}
    out["train"]["target_id"] = out["train"]["subcategory"].map(sub_id)
    return out
