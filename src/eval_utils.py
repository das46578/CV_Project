"""
eval_utils.py — 학습이 끝난 모델을 평가·비교·분석할 때 여러 노트북이 함께 쓰는 도구

  - 저장된 실험 불러오기 (load_run) + 요약 표 (overall, seed_pair, summary_row)
  - 보정 지표 ECE, 신뢰도 그래프
  - 혼동 조합·하위분류 오류율 집계
  - 확률 예측 (predict_probs, predict_with_op), 앙상블, 상품 단위 예측
  - Conformal 예측 집합
  - 이미지 모아 보기 (show_images)
(이 파일을 고치면 노트북 커널을 재시작할 것)
"""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

import fashion_data as fd
import train_utils as tu

CLASSES = fd.CLASS_NAMES
PROB_COLS = [f"prob_{c}" for c in CLASSES]
PRED_BASE_COLS = ["image_id", "image_path", "category", "subcategory", "target_id"]


# ---------------------------------------------------------------------
# 지표
# ---------------------------------------------------------------------
def ece_score(conf, correct, n_bins=15):
    """
    ECE (Expected Calibration Error): '확신도'와 '실제 정답률'이 얼마나 어긋나는지.
    확신도를 n_bins개 구간으로 나눠, 구간마다 |평균 확신도 − 실제 정답률| 을 장수 비율로 가중 평균.
    0에 가까울수록 "90% 확신하면 실제로 90% 맞는" 믿을 만한 모델.
    """
    conf, correct = np.asarray(conf, float), np.asarray(correct, float)
    bins = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(conf, bins[1:-1]), 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            ece += m.mean() * abs(conf[m].mean() - correct[m].mean())
    return ece


def pred_ece(pred):
    return ece_score(pred["confidence"].values, pred["correct"].values)


def verdict(d, noise):
    """차이 d를 시드 변동 noise와 비교한 판정"""
    return "개선" if d > noise else "악화" if d < -noise else "시드 변동 안"


def metrics_of(pred):
    """예측 표 → compute_metrics 결과 + ECE, 오답 수, 확신도 90%+ 오답 수"""
    m = fd.compute_metrics(pred["target_id"].values, pred["pred_id"].values)
    w = pred[~pred["correct"]]
    m.update({"ece": pred_ece(pred), "n_wrong": len(w), "n_conf90_wrong": int((w["confidence"] >= 0.9).sum())})
    return m


# ---------------------------------------------------------------------
# 예측 표 만들기
# ---------------------------------------------------------------------
def pred_frame(frame, y_prob):
    """메타데이터(frame)와 확률(N×5)로 예측 표 생성 — evaluate_checkpoint의 val_predictions.csv와 같은 열"""
    y_prob = np.asarray(y_prob)
    df = frame[PRED_BASE_COLS].copy()
    df["pred_id"] = y_prob.argmax(1)
    df["pred_class"] = [CLASSES[i] for i in df["pred_id"]]
    df["correct"] = df["target_id"] == df["pred_id"]
    df["confidence"] = y_prob.max(1)
    for i, c in enumerate(PROB_COLS):
        df[c] = y_prob[:, i]
    return df


def load_model(run_dir, device, model=None):
    """run_dir/best.pt를 불러 평가 모드 모델 반환 (model을 주면 그 구조에 가중치를 덮어씀)"""
    if model is None:
        model = tu.build_resnet18(num_classes=len(CLASSES), pretrained=False)
    model.load_state_dict(torch.load(Path(run_dir) / "best.pt", map_location=device))
    return model.to(device).eval()


@torch.no_grad()
def predict_probs(model, loader, device, tta=False):
    """loader 전체의 클래스 확률 (N×5)과 걸린 시간(초). tta=True면 좌우 반전 이미지 확률과 평균"""
    model.eval()
    probs, t0 = [], time.time()
    for x, _ in loader:
        x = x.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, enabled=(device.type == "cuda")):
            p = torch.softmax(model(x).float(), dim=1)
            if tta:
                p = (p + torch.softmax(model(torch.flip(x, dims=[3])).float(), dim=1)) / 2   # dims=[3] = 가로 방향 반전
        probs.append(p.float().cpu().numpy())
    if device.type == "cuda":
        torch.cuda.synchronize()
    return np.concatenate(probs), time.time() - t0


@torch.no_grad()
def predict_with_op(model, frame, data_dir, eval_tf, op, device, batch_size=64):
    """
    이미지에 op(PIL → PIL, 예: 흑백·띠 가리기)를 먼저 적용한 뒤 평가 변환 → 확률 (10·12 노트북)
    ※ Windows에서 lambda 변환은 워커 프로세스로 넘길 수 없어 num_workers=0
    """
    from torch.utils.data import DataLoader
    from torchvision import transforms

    tf = transforms.Compose([transforms.Lambda(op), eval_tf])
    loader = DataLoader(fd.FashionDataset(frame, data_dir, transform=tf), batch_size=batch_size,
                        shuffle=False, num_workers=0)
    model.eval()
    return np.concatenate([torch.softmax(model(x.to(device)).float(), 1).cpu().numpy() for x, _ in loader])


def ensemble(preds, label=None):
    """같은 이미지 순서의 예측 표 여러 개 → 확률 평균 예측 표 (label을 주면 load_run과 같은 dict로)"""
    probs = np.mean([p[PROB_COLS].values for p in preds], axis=0)
    out = pred_frame(preds[0], probs)
    return out if label is None else pack(None, out, label)


# ---------------------------------------------------------------------
# 저장된 실험 불러오기
# ---------------------------------------------------------------------
def pack(m, pred, label, summary=None, history=None):
    """평가 결과를 한 dict로 묶음 (m이 None이면 pred로 계산)"""
    m = m if m is not None else fd.compute_metrics(pred["target_id"].values, pred["pred_id"].values)
    w = pred[~pred["correct"]]
    return {"m": m, "pred": pred, "s": summary, "h": history, "label": label, "ece": pred_ece(pred),
            "n_wrong": len(w), "n_conf90": int((w["confidence"] >= 0.9).sum())}


def load_run(run_dir, loader, frame, device, label, model=None):
    """run_dir/best.pt를 loader(보통 Val)로 평가 + summary.json·history.csv까지 읽어 dict로"""
    run_dir = Path(run_dir)
    m, pred = tu.evaluate_checkpoint(run_dir, loader, frame, device, label, show=False, model=model)
    s = json.load(open(run_dir / "summary.json", encoding="utf-8")) if (run_dir / "summary.json").exists() else None
    h = pd.read_csv(run_dir / "history.csv") if (run_dir / "history.csv").exists() else None
    return pack(m, pred, label, s, h)


def run_loader(exp_dir, loader, frame, device):
    """
    노트북에서 짧게 쓰도록 load_run에 공통 인자를 묶어 둔 함수를 돌려줌
      load_run = eu.run_loader(EXP_DIR, loaders_eval["val"], splits["val"], DEVICE)
      R = {"I3": load_run("improve_I3_partial_view_weak", "I3")}
    """
    def _load(run_name, label, model=None):
        return load_run(Path(exp_dir) / run_name, loader, frame, device, label, model=model)
    return _load


# ---------------------------------------------------------------------
# 비교 표
# ---------------------------------------------------------------------
def overall(R, base=None, noise=None):
    """
    실험별 요약 표. base(키)와 noise를 주면 'base 대비' 차이와 판정 열 추가
    열: Val Macro F1, Val Accuracy, (base 대비, 판정), ECE, 오답 수, 확신도 90%+ 오답, best epoch, epochs_run,
        마지막 Train Acc, 총 시간(분)
    """
    rows = []
    for k, r in R.items():
        row = {"실험": r["label"], "Val Macro F1": round(r["m"]["macro_f1"], 4),
               "Val Accuracy": round(r["m"]["accuracy"], 4)}
        if base is not None and base in R:
            d = r["m"]["macro_f1"] - R[base]["m"]["macro_f1"]
            row[f"{R[base]['label']} 대비"] = round(d, 4)
            if noise is not None:
                row["판정(F1)"] = "-" if k == base else verdict(d, noise)
        row.update({"ECE": round(r["ece"], 4), "오답 수": r["n_wrong"], "확신도 90%+ 오답": r["n_conf90"]})
        if r.get("s"):
            row.update({"best epoch": r["s"]["best_epoch"], "epochs_run": r["s"].get("epochs_run")})
        if r.get("h") is not None:
            row["마지막 Train Acc"] = round(r["h"]["train_acc"].iloc[-1], 4)
        if r.get("s"):
            row["총 시간(분)"] = round(r["s"]["total_time_sec"] / 60, 1)
        rows.append(row)
    return pd.DataFrame(rows)


def seed_pair(ra, rb, name):
    """같은 설정의 시드 42·43 결과 두 개 → 한 줄 요약 (F1 각각·평균, ECE 평균, 오답 평균)"""
    f = [ra["m"]["macro_f1"], rb["m"]["macro_f1"]]
    row = {"실험": name, "F1 시드42": round(f[0], 4), "F1 시드43": round(f[1], 4), "F1 평균": round(np.mean(f), 4),
           "ECE 평균": round((ra["ece"] + rb["ece"]) / 2, 4),
           "오답 평균": (ra["n_wrong"] + rb["n_wrong"]) / 2, "90%+ 오답 평균": (ra["n_conf90"] + rb["n_conf90"]) / 2}
    if ra.get("s") and rb.get("s"):
        row["best epoch"] = f'{ra["s"]["best_epoch"]} / {rb["s"]["best_epoch"]}'
    return row


def pair_verdict(d_f1, d_ece, noise):
    """시드 2개 평균 비교의 사전 규칙: F1이 시드 변동보다 높거나, F1이 같은 수준이면서 ECE가 0.01 이상 낮으면 개선"""
    if d_f1 > noise:
        return "개선 (F1)"
    if abs(d_f1) <= noise and d_ece <= -0.01:
        return "개선 (F1 같음 + ECE 낮음)"
    return "악화" if d_f1 < -noise else "차이 없음"


def summary_row(summary, m):
    """02·03: 학습 요약(summary.json) + Val 지표 한 줄"""
    return {
        "실험": summary["run"],
        "전략": summary["config"].get("strategy", "-"),
        "변경": summary["config"].get("tuning_change", "-"),
        "Val Macro F1": round(m["macro_f1"], 4),
        "Val Accuracy": round(m["accuracy"], 4),
        "best epoch": summary["best_epoch"],
        "학습 epoch": summary["epochs_run"],
        "epoch당 시간(초)": round(summary["mean_epoch_time_sec"], 1),
        "총 시간(분)": round(summary["total_time_sec"] / 60, 1),
        "학습 파라미터": f'{summary["trainable_params"]:,}',
    }


# ---------------------------------------------------------------------
# 오답 집계
# ---------------------------------------------------------------------
def conf_pairs(pred, pred_col="pred_class", correct_col="correct"):
    """(실제, 예측) 조합별 오답 수 (Series)"""
    return pred[~pred[correct_col]].groupby(["category", pred_col]).size()


def conf_pairs_sum(*preds):
    """여러 예측 표(예: 시드 42·43)의 조합별 오답 수 합계"""
    out = conf_pairs(preds[0])
    for p in preds[1:]:
        out = out.add(conf_pairs(p), fill_value=0)
    return out


def top_pairs(pred, k=6):
    """가장 많이 헷갈린 (실제 → 예측) 조합 k개 표 (예측 표 기준, 혼동행렬 기준은 tu.top_confusions)"""
    out = conf_pairs(pred).rename("개수").reset_index().rename(columns={"category": "실제", "pred_class": "예측"})
    return out.nlargest(k, "개수").reset_index(drop=True)


def sub_error(*preds):
    """하위분류별 오류율. 예측 표를 여러 개(시드 42·43) 주면 이미지별 오답률을 평균"""
    e = np.mean([(~p["correct"]).astype(float).values for p in preds], axis=0)
    return (preds[0][["category", "subcategory"]].assign(err=e)
            .groupby(["category", "subcategory"])["err"].mean())


def sub_error_table(pred):
    """하위분류별 장수와 오류율 표 (09)"""
    g = pred.groupby(["category", "subcategory"])
    return pd.DataFrame({"장수": g.size(), "오류율": 1 - g["correct"].mean()})


def read_vlm_blind(exp_dir):
    """05 노트북 VLM 결과 중 '블라인드'(정답을 알려 주지 않은) 단계 답변: {image_id: answer dict}"""
    out = {}
    for line in (Path(exp_dir) / "vlm" / "vlm_raw.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if r["stage"] == "blind":
            out[r["image_id"]] = r["answer"]
    return out


# ---------------------------------------------------------------------
# 확신도 기준·Conformal 예측 집합 (08·09)
# ---------------------------------------------------------------------
def coverage_at(pred, th):
    """확신도 ≥ th 인 비율 (= 자동 분류 비율)"""
    return (pred["confidence"] >= th).mean()


def accuracy_at(pred, th):
    """확신도 ≥ th 인 이미지만의 정확도"""
    return pred.loc[pred["confidence"] >= th, "correct"].mean()


def conformal_threshold(probs, y, alpha):
    """보정용 데이터로 기준값 계산: 정답 클래스 확률의 하위 alpha 지점 (표본 크기 보정 포함)"""
    p_true = probs[np.arange(len(y)), y]
    k = int(np.floor(alpha * (len(y) + 1))) - 1       # 하위에서 몇 번째 값인지 (유한 표본 보정)
    return float(np.sort(p_true)[max(k, 0)])


def conformal_sets(probs, th):
    """확률 ≥ th 인 클래스를 모두 후보로 (1등은 항상 포함해 빈 집합 방지)"""
    sets = probs >= th
    sets[np.arange(len(probs)), probs.argmax(1)] = True
    return sets


def describe_sets(sets, y, label):
    """예측 집합 요약 한 줄: 정답 포함률, 평균 후보 수, 후보 수 분포, 후보 1개일 때 정확도"""
    size = sets.sum(1)
    hit = sets[np.arange(len(y)), y]
    return {"데이터": label, "정답 포함률": f"{hit.mean():.1%}", "평균 후보 수": round(size.mean(), 2),
            "후보 1개": f"{(size == 1).mean():.1%}", "후보 2개": f"{(size == 2).mean():.1%}",
            "후보 3개 이상": f"{(size >= 3).mean():.1%}",
            "후보 1개일 때 정확도": f"{hit[size == 1].mean():.2%}",
            "후보 2개 이상일 때 정답 포함": f"{hit[size >= 2].mean():.1%}" if (size >= 2).any() else "-"}


def set_labels(sets):
    """예측 집합 → '후보' 문자열 목록 (예: 'jacket, top')"""
    return [", ".join(c for c, s in zip(CLASSES, row) if s) for row in sets]


# ---------------------------------------------------------------------
# 그림
# ---------------------------------------------------------------------
def reliability(ax, r, color, n_bins=10, min_count=5):
    """신뢰도 그래프 한 줄: 확신도 구간별 (평균 확신도, 실제 정답률). r은 load_run 결과"""
    conf, corr = r["pred"]["confidence"].values, r["pred"]["correct"].values.astype(float)
    bins = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(conf, bins[1:-1]), 0, n_bins - 1)
    keep = [b for b in range(n_bins) if (idx == b).sum() >= min_count]
    ax.plot([conf[idx == b].mean() for b in keep], [corr[idx == b].mean() for b in keep],
            marker="o", color=color, label=f'{r["label"]} (ECE {r["ece"]:.3f})')


def show_images(df, data_dir, caption, title="", per_page=20, cols=5, color=None):
    """
    표(df)의 image_path 이미지를 per_page장씩 나눠 격자로 보여 줌
      caption(row) → 그림 제목 문자열, color(row) → 제목 색 (선택)
    """
    import matplotlib.pyplot as plt

    if len(df) == 0:
        print(f"[{title}] 해당 이미지 없음")
        return
    pages = int(np.ceil(len(df) / per_page))
    for pg in range(pages):
        rows = df.iloc[pg * per_page:(pg + 1) * per_page]
        nrow = int(np.ceil(len(rows) / cols))
        plt.figure(figsize=(cols * 3.6, 4.0 * nrow))
        for i, (_, r) in enumerate(rows.iterrows()):
            with Image.open(Path(data_dir) / r["image_path"]) as img:
                plt.subplot(nrow, cols, i + 1)
                plt.imshow(img.convert("RGB"))
            plt.title(caption(r), fontsize=8, color=color(r) if color else "black")
            plt.axis("off")
        plt.suptitle(f"{title} — {pg + 1}/{pages}페이지" if pages > 1 else title)
        plt.tight_layout()
        plt.show()
