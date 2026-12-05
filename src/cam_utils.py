"""
cam_utils.py — Grad-CAM으로 '모델이 이미지의 어디를 보고 판단했는지' 확인하는 도구 (07·13 노트북)

Grad-CAM: 마지막 합성곱 층(layer4)의 특징 지도에, 클래스 점수에 대한 기울기 평균(채널별 중요도)을 곱해 더한 지도.
값이 클수록 그 클래스라고 판단하는 데 많이 쓰인 영역.
(이 파일을 고치면 노트북 커널을 재시작할 것)
"""

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

import fashion_data as fd
import train_utils as tu


class GradCAM:
    """
    gc = GradCAM(EXP_DIR / run_name, DEVICE)
    cams, probs = gc(x)              # 예측한 클래스 기준
    cams, probs = gc(x, target_ids)  # 지정한 클래스 기준 (예: 정답 클래스)
    """
    def __init__(self, run_dir, device, model=None):
        self.device = device
        self.model = model if model is not None else tu.build_resnet18(num_classes=len(fd.CLASS_NAMES), pretrained=False)
        self.model.load_state_dict(torch.load(Path(run_dir) / "best.pt", map_location=device))
        self.model.to(device).eval()
        self.model.layer4.register_forward_hook(self._save)

    def _save(self, module, inp, out):
        self.acts = out
        out.register_hook(lambda g: setattr(self, "grads", g))   # 역전파 때 기울기 저장

    def __call__(self, x, target=None):
        x = x.to(self.device)
        self.model.zero_grad()
        logits = self.model(x)
        target = logits.argmax(1) if target is None else torch.as_tensor(target, device=self.device)
        logits.gather(1, target.view(-1, 1)).sum().backward()
        w = self.grads.mean(dim=(2, 3), keepdim=True)                 # 채널별 중요도
        cam = F.relu((w * self.acts).sum(1, keepdim=True))            # 중요도 × 특징 지도
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
        cam = cam / cam.flatten(1).max(1)[0].clamp(min=1e-8)[:, None, None]
        return cam.detach().cpu().numpy(), torch.softmax(logits, 1).detach().cpu().numpy()


def load_images(paths, data_dir, eval_tf):
    """이미지 경로 목록 → 평가 변환을 거친 텐서 배치"""
    return torch.stack([eval_tf(Image.open(Path(data_dir) / p).convert("RGB")) for p in paths])


def cams_for(gc, paths, data_dir, eval_tf, targets=None, keep_images=False, bs=32):
    """
    여러 이미지의 Grad-CAM을 bs장씩 나눠 계산 (메모리 절약)
    반환: (이미지 텐서 또는 None, CAM 배열 N×224×224, 확률 N×5)
    """
    paths = list(paths)
    out_x, out_c, out_p = [], [], []
    for b in range(0, len(paths), bs):
        xs = load_images(paths[b:b + bs], data_dir, eval_tf)
        t = None if targets is None else np.asarray(targets)[b:b + bs]
        c, p = gc(xs, t)
        out_c.append(c); out_p.append(p)
        if keep_images:
            out_x.append(xs)
    return (torch.cat(out_x) if keep_images else None), np.concatenate(out_c), np.concatenate(out_p)


def content_box(path, size=224):
    """ResizePadEdge 후 실제 이미지가 차지하는 영역 (x0, y0, 너비, 높이) — 나머지는 패딩"""
    with Image.open(path) as im:
        w, h = im.size
    s = size / max(w, h)
    nw, nh = max(1, round(w * s)), max(1, round(h * s))
    return (size - nw) // 2, (size - nh) // 2, nw, nh


def content_mask(path, size=224):
    """실제 이미지 영역 = True, 패딩 영역 = False 인 224×224 마스크"""
    x0, y0, nw, nh = content_box(path, size)
    m = np.zeros((size, size), bool)
    m[y0:y0 + nh, x0:x0 + nw] = True
    return m


def center_share(paths, cams, width=0.15, size=224):
    """
    패딩을 뺀 옷 영역에서, 가로 가운데 width 너비의 세로 띠에 CAM이 얼마나 몰렸는지 (0~1)
    고르게 퍼져 있으면 약 width (기본 15%)
    """
    out = []
    for p, cam in zip(paths, cams):
        x0, y0, nw, nh = content_box(p, size)
        c = cam[y0:y0 + nh, x0:x0 + nw]
        cx0, cx1 = int(nw * (0.5 - width / 2)), int(nw * (0.5 + width / 2))
        out.append(c[:, cx0:cx1].sum() / max(c.sum(), 1e-8))
    return np.array(out)


def to_image(x, mean, std):
    """정규화된 텐서 한 장 → imshow용 (H, W, 3) 배열"""
    return fd.denormalize(x, mean, std).permute(1, 2, 0).numpy().clip(0, 1)


def overlay(ax, img, cam, title=None, fontsize=8):
    """이미지 위에 CAM을 반투명하게 겹쳐 그림"""
    ax.imshow(img)
    ax.imshow(cam, cmap="jet", alpha=0.45)
    ax.axis("off")
    if title:
        ax.set_title(title, fontsize=fontsize)
