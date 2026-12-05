# 상품 이미지 의류 카테고리 분류

쇼핑몰 상품 사진을 원피스, 재킷, 바지, 스커트, 상의 5개 카테고리로 자동 분류하는 모델을 만들었다. 같은 ResNet18 구조로 처음부터 학습한 것(Scratch)과 ImageNet 사전학습 Transfer Learning을 비교했고, Transfer(Full Fine-tuning)가 Test Macro F1 **0.9416**으로 Scratch(0.8843)보다 **+0.057** 높았다. (부트스트랩 95% 구간 +0.046 ~ +0.069) 학습 시간도 12.0분 → 6.0분으로 더 짧았다.

오류 분석과 VLM 분석을 바탕으로 개선 실험 16개를 했지만 Val Macro F1은 0.94~0.95 사이에 머물러 기준 모델 대비 시드 변동(0.0052)을 넘는 향상은 없었다. 그 이유를 찾기 위해 Val 오답 90장의 정답/예측을 가린 채 직접 검토했고, **오답의 69%가 사람도 헷갈리는 옷, 레이블 의심, 일부만 찍힌 사진처럼 이미지만으로 고치기 어려운 오류**라는 것을 확인했다. 남은 개선 방향은 모델 설정보다 레이블 기준 정리와 데이터 보강이라고 판단했다.

## 1. 프로젝트 개요

- **해결하려던 문제:** 판매자가 상품 사진을 올리면 카테고리를 자동으로 분류해 등록 작업을 줄이는 상황을 가정했다. 카테고리를 잘못 분류하면 검색 및 추천에서 상품이 노출되지 않으므로 **옷을 얼마나 정확히 분류하느냐**가 목표이다.
- **목표와 평가 기준:**
  - 핵심 지표는 **Macro F1**(5개 클래스를 똑같이 중요하게 보기 때문)로 정했다.
  - 보조 지표는 Accuracy, 클래스별 Precision, Recall, F1, 혼동행렬, ECE(확신도와 실제 정답률의 차이)
  - 특히 확인할 혼동: 상의↔원피스, 원피스↔스커트, 재킷↔상의
  - 모델 선택과 개선 실험은 **Val**로만 하고, **Test는 최종 모델을 정한 뒤 한 번만** 평가했다.
  - 개선 판단 규칙: Val Macro F1이 시드 변동(0.0052)보다 크게 오르거나 ECE가 0.01 이상 좋아져야 채택한다. 시드 변동 0.0052는 같은 설정을 시드 42, 43으로 학습했을 때의 차이로 정한 **프로젝트 내 경험적 기준**이며, 통계적 유의성 기준은 아니다.

| 항목 | 내용 |
|---|---|
| 기간 | 2026.11.26 ~ 2026.12.07 |
| 사용 데이터 | Fashion200K 기반 교육용 데이터 (Han et al., *Automatic Spatially-aware Fashion Concept Discovery*, ICCV 2017). Train 8,522 / Val 1,722 / Test 2,597장, 5개 클래스, 하위분류 31개 |
| 주요 기술 | Python 3.14, PyTorch 2.10 (CUDA 12.8), torchvision ResNet18, scikit-learn, pandas, matplotlib, Grad-CAM, OpenAI API (VLM 분석) |
| 학습 환경 | NVIDIA GeForce RTX 5060 Laptop GPU (8GB), Windows 11 |

## 2. 프로젝트 구조

```text
project/
├── README.md
├── pyproject.toml                  # 패키지 목록 (uv)
├── uv.lock                         # 패키지 버전 고정 (uv)
├── .python-version                 # Python 3.14
├── .gitignore                      # fashion_dataset/, *.pt·*.pth, .env 제외
├── src/                            # 노트북이 함께 쓰는 모듈
│   ├── fashion_data.py             # 데이터셋·전처리(비율 유지 Resize + Padding)·증강
│   ├── train_utils.py              # 모델 생성·학습 루프·실험 저장/불러오기
│   ├── eval_utils.py               # 지표(Macro F1·ECE)·혼동 조합·시드 비교·정책 계산
│   └── cam_utils.py                # Grad-CAM
├── notebooks/
│   ├── EDA_v3.ipynb                # 데이터 탐색
│   ├── 01_dataset.ipynb            # 전처리·증강·평가 기준
│   ├── 02_scratch.ipynb            # ResNet18 Scratch (S1, S2)
│   ├── 03_transfer.ipynb           # Transfer Learning (T1~T4)
│   ├── 04_compare_error.ipynb      # Scratch vs Transfer 비교·오류 분석
│   ├── 05_vlm_analysis.ipynb       # VLM 오분류 분석
│   ├── 06_improvement.ipynb        # 개선 실험 1 (I1, I3~I5, TTA)
│   ├── 07_improvement2.ipynb       # 진단(ECE·Grad-CAM) + 개선 실험 2 (I6~I11)
│   ├── 08_improvement3.ipynb       # 개선 실험 3 (I12, I16) + 오답 블라인드 검토 + 정책
│   ├── 09_final_test.ipynb         # 최종 모델 Test 1회 평가
│   ├── 10_color_check.ipynb        # 추가 분석: 색 지름길 확인
│   ├── 11_oversampling.ipynb       # 추가 탐색: 하위분류 오버샘플링 (Val만)
│   ├── 12_occlusion_check.ipynb    # 추가 분석: 가운데 가리기 진단
│   └── 13_gradcam_test_errors.ipynb # 추가 분석: Test 오답 Grad-CAM
├── eda_outputs/                    # metadata_clean.csv 등 EDA 결과
├── experiments/                    # 실험별 history.csv·summary.json·val_predictions.csv (best.pt 제외)
├── figures/                        # README 그림
├── submission/                     # daily 진행 과정
└── fashion_dataset/                # 원본 데이터 (저장소에 포함하지 않음, 직접 준비)
```

## 3. 설치 및 실행 방법

### 환경 설치

- Python 버전은 `.python-version`, 패키지와 버전은 `pyproject.toml` 및 `uv.lock`을 확인합니다.
- [uv 공식 설치 안내](https://docs.astral.sh/uv/getting-started/installation/)에 따라 uv를 설치한 뒤 의존성을 설치합니다.

```bash
git clone <repository-url>
cd <repository-name>
uv sync
```

- GPU 학습에는 CUDA 버전에 맞는 PyTorch가 필요합니다. [pytorch.org 설치 선택기](https://pytorch.org/get-started/locally/)에서 확인합니다.

### 데이터 준비 및 실행

1. 데이터 폴더를 프로젝트 루트의 `fashion_dataset/`에 둡니다 (`metadata.csv`와 그 안의 `image_path` 기준 이미지들).
2. VS Code에서 **프로젝트 폴더 자체**(`pyproject.toml`이 있는 폴더)를 열고, **Select Kernel**에서 프로젝트 `.venv`의 Python을 선택합니다.
   - 각 노트북의 첫 코드 셀이 작업 폴더를 프로젝트 루트로 옮기고 `src/`를 import 경로에 추가합니다. 노트북은 이 셀부터 실행합니다.
3. VLM 분석(05)을 다시 실행하려면 프로젝트 폴더에 `.env` 파일을 만들고 `OPENAI_API_KEY=...`를 적습니다. (`.env`는 `.gitignore`에 포함)
4. 아래 순서로 실행합니다. 각 실험은 `experiments/<실험명>/`에 `best.pt`와 `summary.json`이 있으면 다시 학습하지 않고 저장된 기록을 불러옵니다.

| 순서 | 파일 | 내용 |
|---|---|---|
| 0 | [`EDA_v3.ipynb`](notebooks/EDA_v3.ipynb) | 데이터 탐색, `eda_outputs/metadata_clean.csv` 생성 |
| 1 | [`01_dataset.ipynb`](notebooks/01_dataset.ipynb) | 전처리·증강·평가 기준, `experiments/common_config.json` 생성 |
| 2 | [`02_scratch.ipynb`](notebooks/02_scratch.ipynb) | Scratch 학습 (S1, S2) |
| 3 | [`03_transfer.ipynb`](notebooks/03_transfer.ipynb) | Transfer 학습 전략 비교 (T1~T4) |
| 4 | [`04_compare_error.ipynb`](notebooks/04_compare_error.ipynb) | 두 학습 방식 비교, 오류 분석 |
| 5 | [`05_vlm_analysis.ipynb`](notebooks/05_vlm_analysis.ipynb) | VLM 오분류 분석 (API 키 필요) |
| 6~8 | [`06`](notebooks/06_improvement.ipynb) · [`07`](notebooks/07_improvement2.ipynb) · [`08`](notebooks/08_improvement3.ipynb) | 개선 실험, 오답 블라인드 검토, 최종 모델 결정 |
| 9 | [`09_final_test.ipynb`](notebooks/09_final_test.ipynb) | 최종 모델 Test 1회 평가 |
| 10~13 | [`10`](notebooks/10_color_check.ipynb) · [`11`](notebooks/11_oversampling.ipynb) · [`12`](notebooks/12_occlusion_check.ipynb) · [`13`](notebooks/13_gradcam_test_errors.ipynb) | Test 이후 추가 분석 (모델, Test 점수는 바꾸지 않음) |

## 4. 수행 내역

| 작업 구분 | 직접 수행한 작업 | 근거 자료 |
|---|---|---|
| 데이터 이해 | 클래스 균형(19~21%) 확인, 빈 이미지 1장 제외, 종횡비만으로 Val 40% 맞힐 수 있다는 **지름길 위험** 확인, 상품 단위 분할(분할 간 겹침 없음) 확인 | [`EDA_v3.ipynb`](notebooks/EDA_v3.ipynb) |
| 전처리·평가 기준 | 옷 길이 정보를 지키기 위해 Center Crop 대신 비율 유지 Resize + 가장자리색 Padding(224×224) 선택. 증강은 좌우 반전·밝기/대비 ±10%만. 학습 전에 Macro F1을 핵심 지표로 고정 | [`01_dataset.ipynb`](notebooks/01_dataset.ipynb) |
| Scratch 학습 | S1 곡선(불안정·과적합)을 보고 조건 하나(Cosine 스케줄러)만 바꿔 S2 학습 | [`02_scratch.ipynb`](notebooks/02_scratch.ipynb) |
| Transfer 학습 | Full / Partial / Feature Extraction / 증강 끔 4가지 비교, 학습 범위가 넓을수록 좋다는 것 확인 | [`03_transfer.ipynb`](notebooks/03_transfer.ipynb) |
| 오류 분석 | 혼동 조합·하위분류별 오류율·종횡비·배경·크기 분석, 오분류 이미지 직접 관찰 | [`04_compare_error.ipynb`](notebooks/04_compare_error.ipynb) |
| VLM 분석 | 오분류 39장 + 맞힌 이미지 40장을 VLM에 블라인드 분류·조건 태깅시켜 개선 가설 도출 (**VLM 결과는 가설 근거로만 사용**) | [`05_vlm_analysis.ipynb`](notebooks/05_vlm_analysis.ipynb) |
| 개선 실험 | 가설 4개로 16개 실험, 시드 2개로 판단 기준 설정, ECE·Grad-CAM으로 원인 진단 | [`06`](notebooks/06_improvement.ipynb) · [`07`](notebooks/07_improvement2.ipynb) · [`08`](notebooks/08_improvement3.ipynb) |
| 오답 블라인드 검토 | Val 오답 90장을 정답·예측을 가리고 무작위 순서로 직접 분류 → 오류 유형 A~E로 나눔 | [`08_improvement3.ipynb`](notebooks/08_improvement3.ipynb) |
| 최종 평가 | Test 1회 평가, 부트스트랩 신뢰구간, 남은 약점 정리, 애매한 이미지 처리 정책 적용 | [`09_final_test.ipynb`](notebooks/09_final_test.ipynb) |
| 추가 분석 | 색 지름길(10), 오버샘플링(11, Val만), 가운데 가리기(12), Test 오답 Grad-CAM(13) | [`10`](notebooks/10_color_check.ipynb) · [`11`](notebooks/11_oversampling.ipynb) · [`12`](notebooks/12_occlusion_check.ipynb) · [`13`](notebooks/13_gradcam_test_errors.ipynb) |
| 코드 정리 | 중복 함수를 `src/` 모듈 4개로 분리해 모든 노트북을 재학습 없이 다시 실행 가능하게 정리 | [`src/`](src) |

## 5. 문제 해결 과정

### 주요 접근

- **전처리**: 이 문제는 "옷이 어디까지 내려오는가"(상의 vs 원피스, 미니 vs 맥시)가 핵심 정보라, 위아래를 자르는 Center Crop과 Random Crop을 쓰지 않았다. Scratch와 Transfer가 **같은 입력 이미지**를 보도록 전처리를 통일하고, 정규화만 각각(Train 통계 / ImageNet 통계)에 맞췄다.
- **한 번에 하나만 바꾸기**: S1→S2, T1→T2, T3 모두 조건 하나만 바꿔 원인을 구분했다. 예외인 T4(학습 범위와 학습률을 함께 변경)는 그 점을 기록했다.
- **판단 기준 먼저 정하기**: 개선 실험 전에 "시드 변동 이상 + ECE 0.01 이상" 규칙을 정하고, 결과를 본 뒤에 기준을 바꾸지 않았다. 여러 실험을 Val로 비교하면 Val에 맞춰질 수 있으므로, 최종 모델은 Test 전에 고정했다.

### 중요한 문제와 판단 ① — 개선 실험이 점수를 올리지 못함

- **문제·관찰:** 오류 분석과 VLM 분석에서 찾은 약점(잘린 사진, 과신, 비슷한 옷 구분)을 겨냥해 실험했지만 13번째 실험까지 Val Macro F1이 0.94~0.95에서 움직이지 않았다.
- **판단 근거:** VLM은 오답 39장 중 62%를 "정답 클래스로 보인다"고 했기 때문에 처음에는 모델이 고칠 여지가 크다고 봤다. 그런데 Grad-CAM에서 모델은 배경이 아니라 단추·앞여밈·소매 같은 옷의 특징을 보고 있었고, top↔jacket 오답에는 가디건·조끼 같은 경계 옷이 많았다. "모델이 고칠 수 있는 오류가 실제로 얼마나 되는가"를 먼저 알아야 했다.
- **수행한 작업:** Val 오답 90장을 **정답·예측·하위분류를 가리고 무작위 순서로** 사진만 보고 분류했다. 내 답과 정답을 비교해 유형을 자동으로 정했다.

| 유형 | 뜻 | 장수 |
|---|---|---|
| A | 레이블이 틀린 것으로 보임 | 6 (7%) |
| B | 사람이 봐도 애매한 옷 | 42 (47%) |
| C | 옷이 여러 벌이라 상품을 정할 수 없음 | 1 (1%) |
| D | 일부만 찍혀 판단 불가 | 13 (14%) |
| **E** | **정답이 분명한데 모델이 틀림** | **28 (31%)** |

- **판단의 변화:** 모델이 더 배워서 고칠 수 있는 오류(E)는 31%였고, 69%는 이미지만으로 고치기 어려운 오류였습니다. 그래서 모델 설정을 더 바꾸는 실험을 멈추고 최종 모델을 I3로 확정했습니다. 남은 개선 방향은 **레이블 기준 정리**(예: 가디건·셔켓은 top인가 jacket인가)와 **셔츠형 상의 데이터 보강**으로 정리했다. VLM 판단과도 비교했는데, VLM은 "잘림"을 사람보다 훨씬 넓게 판단해서(VLM 잘림 16장 중 사람이 판단 불가로 본 것 3장) VLM 결과만으로 원인 비율을 정하면 안 된다는 것도 알게 됐다.

### 중요한 문제와 판단 ② — "과신한다"는 가설이 틀렸던 이유

- **문제·관찰:** T1 오답 92장 중 48장(52%)이 확신도 90% 이상이어서 모델이 자신 있게 틀린다고 봤다.
- **수행한 작업:** Label Smoothing(0.05·0.1·0.2)을 적용했고, 90%+ 오답은 37 → 17 → 9 → 0장으로 줄었다.
- **판단 근거:** 그런데 F1은 오르지 않았고, 전체 예측을 기준으로 ECE를 재 보니 I3는 이미 0.028로 확신도가 잘 맞는 모델이었다. Label Smoothing을 세게 할수록 ECE는 0.047 → 0.091 → 0.173으로 나빠졌다. (맞힌 이미지의 확신도까지 함께 낮아짐)
- **판단의 변화:** "과신"은 오답 일부만 본 결과였다. 이후 확신도 관련 판단은 90%+ 오답 수만이 아니라 ECE와 신뢰도 그래프를 함께 보고 하도록 바꿨다.

## 6. 주요 실험 및 결과

### 학습 전략 비교

모든 실험은 같은 데이터 분할, 같은 전처리, RTX 5060 Laptop GPU, batch 64, AMP, Adam(weight decay 1e-4), seed 42 조건입니다. 학습 시간은 **실험 1회 실행 시간**이다.

| 비교 항목 | Scratch S1 | Scratch S2 | **Transfer T1 (Full)** | Transfer T2 (Partial) | Transfer T4 (Feature Extraction) |
|---|---|---|---|---|---|
| 초기 가중치 | 무작위 | 무작위 | ImageNet (IMAGENET1K_V1) | ImageNet | ImageNet |
| 학습 범위 | 전체 | 전체 | 전체 | layer4 + 출력층 | 출력층만 |
| 학습률 / 스케줄러 | 1e-3 / 없음 | 1e-3 / Cosine | 1e-4 / Cosine | 1e-4 / Cosine | 1e-3 / Cosine |
| 전체 파라미터 수 | 11,179,077 | 11,179,077 | 11,179,077 | 11,179,077 | 11,179,077 |
| 학습 가능 파라미터 수 | 11,179,077 | 11,179,077 | 11,179,077 | 8,396,293 | 2,565 |
| 학습 Epoch (best) | 22 (15) | 30 (30) | 15 (11) | 10 (5) | 10 (5) |
| 학습 시간 | 9.0분 | 12.0분 | 6.1분 | 3.5분 | 3.6분 |
| Validation Macro F1 | 0.8565 | 0.8932 | **0.9463** | 0.9336 | 0.8667 |

- **수렴 속도:** epoch당 시간은 Scratch와 Full Fine-tuning이 약 24초로 같다 (구조·학습 파라미터 수가 같음). 차이는 필요한 epoch 수에서 나왔다. T1은 **1 epoch(0.4분)** 만에 Val F1 0.9215로 Scratch 최고(0.8932, 30 epoch·12.0분)를 넘었다.
- **과적합:** S2는 Train Accuracy 1.000, Val Loss 0.331 → 0.417로 과적합 신호가 있었다. T1도 Train을 다 외웠지만 Val Loss가 0.22~0.25에서 올라가지 않아 해로운 과적합보다는 "빨리 배우고 정체한 상태"로 판단했다. T4는 Train Accuracy가 0.881에서 멈춘 **학습 부족**이었다.
- **학습 범위:** Feature Extraction → Partial +0.067, Partial → Full +0.013. 향상의 대부분은 layer4를 상품 사진에 맞게 조정하는 데서 나왔고, 앞쪽 레이어까지 조정하면 조금 더 좋아졌다. 성능이 가장 높고 모든 클래스에서 앞선 **Full Fine-tuning**을 선택했다.
- **클래스별:** 가장 크게 좋아진 클래스는 Scratch에서 가장 약했던 jacket(F1 +0.100)과 top(+0.097)이다. 재킷↔상의 혼동은 86장 → 33장으로 줄었지만, Transfer에서도 여전히 가장 많은 혼동이다.

### 주요 실험 및 개선 결과

| 시도 또는 방법 | 목적·변경 내용 | 검증 결과 (Val Macro F1) | 해석 및 결정 |
|---|---|---|---|
| Scratch — 기본 학습 (S1) | Adam lr 1e-3 고정, 최대 30 epoch | 0.8565 | Val이 크게 출렁이고 약한 과적합 (Train 0.928 vs Val 0.854). 학습률을 줄이지 않는 것이 원인으로 보임 |
| Scratch — 튜닝 (S2) | Cosine 스케줄러 추가 (하나만 변경) | 0.8932 (+0.037) | 후반 안정, Scratch 대표. 과적합은 남음 |
| Transfer — 기본 학습 (T1) | ImageNet 가중치, 전체 학습, lr 1e-4 | 0.9463 | Transfer 대표. 이후 개선 실험의 기준 |
| Transfer — 튜닝 (T2·T3·T4) | 학습 범위 축소 / 증강 끔 / 출력층만 | 0.9336 / 0.9428 / 0.8667 | 모두 T1보다 낮음 → Full Fine-tuning + 현재 증강 유지 |
| 오류 분석 기반 개선 (I3) | 잘린 사진 약점 → 약한 부분 보기 증강 (확률 30%, 70~100% 영역) | 0.9475 (2시드 평균 0.9460) | 잘린 사진 정답률 0.421 → 0.579, 전체는 T1과 같은 수준 → **최종 모델** |
| 그 외 개선 실험 15개 | 아래 가설별 정리, 전체 목록은 부록 | 0.9327 ~ 0.9481 | 시드 변동 이상 향상 없음 |

#### 가설별 정리

![Val Macro F1 by experiment](figures/val_f1_experiments.png)

회색 띠는 I3 ± 시드 변동(0.0052)이다. 기준을 넘어 좋아진 실험은 없고 띠 아래로 떨어진 실험(I1, LS 0.2, AdamW, 하위분류 31개)은 악화로 판단했다.

1. **잘린 사진에 약하다** (근거: VLM 조건 비교에서 틀린 이미지의 56%가 잘린 사진, 맞힌 이미지는 32%)
   - I1(강한 부분 보기): 잘린 사진 정답률은 +13%p 올랐지만 길이 정보가 사라져 dress→skirt 3 → 7장, 전체 −0.008
   - I3(약하게): 잘린 사진 +15.8%p, dress→skirt 2장으로 부작용 없음 → 채택. I7(가로만 자르기)은 I3와 같아 더 얻을 것이 없었음
2. **과신한다** → Label Smoothing(I5·I6). 위 "판단 ②"처럼 ECE로 보니 과신 문제가 아니었음
3. **비슷한 옷 구분이 약하다** (근거: 하위분류별 오류율 차이, 비전형적 모양 이미지 오류율 1.6~1.8배)
   - I8 Focal Loss: top↔jacket 36 → 40장, 효과 없음
   - I11 하위분류 31개로 학습: −0.0133 악화. 상위 클래스만 맞으면 되는 구분(블라우스 vs 셔츠 등)까지 학습하게 되고, 와이드 팬츠가 롱스커트와 가까운 작은 무리가 되어 pants→skirt 26 → 32장
   - I12 하위분류를 보조 목표로(Multi-task): I11의 부작용은 사라졌지만 향상은 없음 (+0.0013)
4. **학습 조건** — epoch 25(I4), AdamW(I9), 앙상블(I16), TTA: 앙상블은 ECE 0.017로 확신도는 좋아졌지만 F1 +0.0021에 추론 비용 2배라 채택하지 않음. 두 모델이 함께 틀린 이미지가 63장으로, 평균으로 고칠 수 없는 오답이 절반 이상이었음

### 최종 결과 및 해석

- **최종 모델:** I3 — ImageNet 사전학습 ResNet18 Full Fine-tuning + 약한 부분 보기 증강. Val Macro F1 0.9475로 선정
- **Test 결과 (2,597장, 1회 평가):**

| 모델 | Test Macro F1 | 95% 구간 | Accuracy | ECE |
|---|---|---|---|---|
| **I3 (최종)** | **0.9416** | 0.9321 ~ 0.9505 | 0.9419 | 0.026 |
| T1 (Transfer 기준) | 0.9471 | — | — | — |
| S2 (Scratch 대표) | 0.8843 | — | — | 0.069 |

- **결과의 의미:**
  - Val → Test 차이는 −0.006으로 작아, 실험을 Val로 여러 번 비교하면서 생길 수 있는 Val 과적합은 크지 않았다.
  - **Transfer > Scratch**는 Test에서도 확인됐다. (I3 − S2 +0.0572, 구간 +0.046 ~ +0.069, 0 미포함)
  - **I3와 T1은 차이가 없다.** (I3 − T1 −0.0056, 구간 −0.013 ~ +0.002, 0 포함). Test에서는 T1이 수치상 조금 높았지만, 최종 모델은 Test 전에 정했으므로 바꾸지 않았다. "개선 실험은 전체 점수를 올리지 못했다"는 Val의 결론이 Test에서도 그대로 확인된 것이다.
- **남은 약점:** 클래스 F1은 top이 0.899로 가장 낮고, 가장 많은 혼동은 **top→jacket 33장 (오답의 22%)** 이다. 하위분류 오류율 순위는 Val과 스피어만 상관 0.65로, 약점이 Test에서도 대체로 같은 곳에 있었다.
- **참고 — 애매한 이미지 처리 정책 (모델은 그대로, Val에서 정한 기준을 Test에 적용):**
  - 확신도 0.992 이상만 자동 분류: 자동 76.4% (정확도 99.09%), 나머지는 사람 검수
  - Conformal 예측 집합(목표 99%): 정답 포함률 99.0%, 평균 후보 1.33개
  - 판매자가 후보 중 정답을 고른다고 가정한 시뮬레이션에서, 잘못 등록되는 상품이 151개(5.8%) → 25개(1.0%)
  - 한계: 레이블이 틀린 사진은 확신도가 높아(중앙값 0.993) 이 방식으로 걸러지지 않는다.

### Test 이후 추가 분석 (최종 모델·Test 점수는 바꾸지 않음)

가장 큰 혼동인 top→jacket의 원인을 좁히기 위한 분석입니다. 11은 Test 오답을 보고 주제를 정했기 때문에 Val로만 비교했습니다.

| 분석 | 질문 | 결과 |
|---|---|---|
| 10 색 지름길 | 데님·카키 색이 재킷 단서인가? | 데님은 기각. 흑백으로 만들면 모든 top의 jacket 확률이 오히려 올라감 → 색은 top 구분에 도움이 됨. 카키는 표본이 작아(Test 오답 4장) 미확정 |
| 11 오버샘플링 | 셔츠·블라우스를 2배 자주 보여 주면? | top→jacket 40 → 30장(2시드 합)으로 줄었지만, epoch당 top 비중이 늘어 pants→skirt 26 → 38장. 전체 0.9420 (−0.0040, 시드 변동 안) |
| 12 가운데 가리기 | 가운데 여밈을 가리면 top→jacket이 줄까? | 반대로 top→jacket 6.1% → 50.4%. 배경색 띠가 "열린 재킷" 모양을 만들었음 → 모델이 **가운데 세로 분할선 = 재킷** 단서에 강하게 기댐 |
| 13 Test 오답 Grad-CAM | top→jacket 오답은 어디를 보나? | 맞히든 틀리든 몸통 가운데를 봄. 그 자리에 단추 줄·주머니·겹친 앞판·겉옷이 있으면 jacket, 목선·어깨·밑단이 강하면 top |

→ 모델은 **가운데 앞판의 구조(여밈·겹침·패널)** 를 재킷의 핵심 근거로 쓰고, 앞 단추 줄이 있는 셔츠나 랩 블라우스가 이 단서와 비슷해서 top→jacket이 생긴다고 정리했다.

### 주요 결과 시각화

#### 학습 곡선 (Scratch S2 vs Transfer T1)

![Learning Curves](figures/learning_curves.png)

T1은 1 epoch 만에 S2의 최고 성능을 넘고 Val Loss가 0.22~0.25에서 유지된다. S2는 Val이 크게 출렁이다가 Cosine 스케줄러로 후반에 안정되지만, Val Loss가 0.331 → 0.417로 오르는 과적합 신호가 남는다.

#### 최종 모델 Test 혼동행렬

![Confusion Matrix](figures/confusion_matrix_test.png)

top→jacket(33), dress→top(24), jacket→top(21) 순으로 많이 틀렸고, pants·skirt는 F1 0.96 이상이다.

#### 가운데 가리기 진단

![Occlusion Check](figures/occlusion_check.png)

몸통 가운데를 배경색 띠로 가리면 상의가 재킷으로 바뀐다. 모델이 가운데 세로 분할 모양을 재킷 단서로 쓴다는 직접적인 근거이다.

#### top→jacket 오답 Grad-CAM

![Grad-CAM](figures/gradcam_top_jacket.png)

같은 사진에서 jacket 근거는 단추 줄·주머니가 있는 가운데 앞판, top 근거는 목선·어깨선·밑단에 있다.

## 7. 한계 및 배운 점

- **한계:**
  - 비교 기준 구조를 ResNet18·224×224로 고정해 더 큰 모델이나 해상도의 효과는 확인하지 않았다.
  - 개선 실험 대부분은 시드 하나로 돌렸고, 판단 기준(시드 변동 0.0052)도 시드 2개로 정한 경험적 기준이다.
  - Scratch S2의 과적합은 기록만 하고 따로 대응하지 않았다.
  - Conformal 99% 기준값은 Val 하위 1%(약 17장)로 정해 표본에 민감하다.
  - Grad-CAM은 7×7 해상도라 위치가 대략적이고, 12의 가리기 방법은 새로운 경계선을 만들어 "단서 지우기" 실험으로는 적절하지 않았다 (인페인팅이 필요).
  - 오답 검토 중 Val 안에 같은 사진이 두 장씩 들어 있는 경우를 10쌍 발견했다.
- **배운 점:**
  - **오답 전체를 직접 검토하는 일을 더 일찍 했다면 실험 수를 줄일 수 있었다.** 고칠 수 있는 오류가 31%뿐이라는 것을 먼저 알았다면 학습 설정을 바꾸는 실험보다 레이블, 데이터 쪽을 먼저 봤을 것 같다.
  - 일부 사례(확신도 상위 오답, VLM 결과)만 보고 원인을 정하면 틀릴 수 있다. "과신"은 ECE로, "잘림"은 사람 검토로 다시 확인하자 결론이 달라졌다.
  - 특정 혼동을 줄이는 변경(부분 보기 강하게, 오버샘플링, 하위분류 학습)은 다른 클래스의 혼동을 늘리는 경우가 많았다. 노린 곳과 함께 다른 클래스 변화를 항상 확인해야 한다.
  - 결과를 본 뒤 기준을 바꾸지 않도록 판단 규칙을 실험 전에 정해 두는 것이 결론을 지키는 데 도움이 됐다.
- **다음 접근:**
  - 가디건, 셔켓, 조끼처럼 경계에 있는 옷의 **레이블 기준을 먼저 정리**하고 레이블 의심 사진을 점검한다.
  - 클래스 비율은 유지한 채 top 안에서만 셔츠형 상의 비중을 늘리는 방식으로 데이터 보강을 시도한다.
  - 잘린 사진, 원단 확대 사진을 먼저 가려내는 입력 검사 단계를 둔다.
  - 옷이 여러 벌 보이는 사진은 단일 분류 구조의 한계이므로, 의류 탐지 후 상품 옷을 고르는 2단계 구조를 검토한다.

## 부록. 개선 실험 전체 목록 (Val Macro F1, 기준 I3 0.9475)

| 실험 | 가설 | 변경 내용 | Val Macro F1 | 판단 |
|---|---|---|---|---|
| T1 시드 43 | — | 시드만 변경 | 0.9411 (평균 0.9437) | 시드 변동 0.0052 측정 |
| I1 | 잘린 사진 | 부분 보기 증강 확률 50%, 50~100% 영역 | 0.9383 | 길이 정보 손실로 악화 |
| I3 | 잘린 사진 | 부분 보기 증강 확률 30%, 70~100% 영역 | 0.9475 (시드 43 0.9445, 평균 0.9460) | **최종** |
| I4 | 학습 조건 | epoch 15 → 25 | 0.9439 | 더 학습해도 오르지 않음 |
| I5 | 과신 | Label Smoothing 0.1 | 0.9428 | 90%+ 오답 37 → 9, ECE 0.091로 악화 |
| I6a | 과신 | Label Smoothing 0.05 | 0.9457 | 효과 없음 |
| I6b | 과신 | Label Smoothing 0.2 | 0.9404 | 악화 (ECE 0.173) |
| I7 | 잘린 사진 | 가로로만 자르기 | 0.9475 | I3와 같음 |
| I8 | 비슷한 옷 | Focal Loss | 0.9450 | top↔jacket 36 → 40 |
| I9 | 과적합 | AdamW, weight decay 0.05 | 0.9405 | 악화, Train Acc 그대로 |
| I10 | 조합 | 규칙 통과 실험(I7)만 조합 | 2시드 평균 0.9463 | 차이 없음 |
| I11 | 비슷한 옷 | 하위분류 31개로 학습 후 합산 | 2시드 평균 0.9327 | 악화 |
| I12 | 비슷한 옷 | Multi-task (5개 + 하위분류 보조, λ=0.3) | 2시드 평균 0.9473 | 차이 없음 |
| I16 | 학습 조건 | I3 시드 42·43 앙상블 | 0.9481 | ECE 0.017로 개선, F1 차이 없음, 추론 2배 |
| TTA | 학습 조건 | 좌우 반전 TTA | 0.9433 | 효과 없음 |
| I17 (Test 이후, Val만) | 비슷한 옷 | shirts·blouses 2배 오버샘플링 | 2시드 평균 0.9420 | top→jacket 감소, 다른 혼동 증가 |
