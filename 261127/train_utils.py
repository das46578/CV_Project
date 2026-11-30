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

    criterion = nn.CrossEntropyLoss()     # 다중 분류의 기본 손실 함수 (정답 클래스 확률이 낮을수록 손실 큼)
    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None

    epochs = config["epochs"]
    patience = config.get("early_stopping_patience")
    best_f1, best_epoch, wait = -1.0, 0, 0
    history = []
    start_all = time.time()

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        train_loss, train_acc = train_one_epoch(model, loaders["train"], criterion, optimizer, device, scaler)
        val_loss, y_true, y_pred, _ = evaluate(model, loaders["val"], criterion, device)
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
def evaluate_checkpoint(run_dir, loader, frame, device, title="", show=True):
    """
    run_dir/best.pt를 불러 loader(보통 Val)로 평가하고,
    클래스별 지표·혼동행렬을 보여 준 뒤 예측 결과를 run_dir/val_predictions.csv로 저장.
    (가중치 구조는 Scratch·Transfer가 같으므로 pretrained=False로 틀만 만들고 가중치를 덮어씀)
    """
    import matplotlib.pyplot as plt

    run_dir = Path(run_dir)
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
