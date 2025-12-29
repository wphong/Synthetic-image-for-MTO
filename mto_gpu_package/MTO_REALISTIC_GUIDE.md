# MTO-Realistic Dataset Generation - Quick Start Guide

## 🎯 실제 Foundry MTO Workflow에 맞춘 솔루션

### ✅ 운표님 요구사항 반영
1. ✅ **1-2개 레이어만** (한 shot에)
2. ✅ **RGB Calibre 색상** (Red=M1, Green=M2, Blue=M3, etc.)
3. ✅ **Missing pattern 검사** (주요 defect)
4. ✅ **Layer-by-layer MTO** (M1→VIA1→M2→VIA2→...)

---

## 🚀 즉시 시작

### Step 1: MTO-Realistic 패턴 생성

```bash
python mto_realistic_generator.py
```

**생성 결과:**
```
12가지 MTO 시나리오 x 5 samples = 60 images

시나리오:
├─ M1_MTO          (M1만)                    - 5 images
├─ M2_MTO          (M2만)                    - 5 images  
├─ M3_MTO          (M3만)                    - 5 images
├─ M4_MTO          (M4만)                    - 5 images
├─ VIA1_MTO        (M1 + VIA1)               - 5 images
├─ VIA1_STACK      (M1 + VIA1 + M2)          - 5 images
├─ VIA2_MTO        (M2 + VIA2)               - 5 images
├─ VIA2_STACK      (M2 + VIA2 + M3)          - 5 images
├─ VIA3_MTO        (M3 + VIA3)               - 5 images
├─ VIA3_STACK      (M3 + VIA3 + M4)          - 5 images
├─ POLY_MTO        (POLY만)                  - 5 images
└─ CONT_MTO        (POLY + CONT)             - 5 images
```

### Step 2: Defect 추가 & Dataset 생성

```bash
python dataset_builder.py \
  --input mto_realistic_patterns/ \
  --output mto_final_dataset \
  --samples 3
```

**주의**: 60개 이미지 x 3 samples x 4 corners = 720 images 생성
- 시간이 걸릴 수 있습니다 (5-10분)
- 작게 시작하려면 `--samples 2`

---

## 📊 생성되는 Defect 타입

### 1. **Missing Pattern** (MTO 핵심!)
```python
- Random missing: 10-20% features 누락
- Partial missing: 불완전한 패턴
- Clustered missing: 국부적 누락 (process failure)
```

### 2. **Other Defects**
```python
- Bridging: shorts
- Necking/Opens: line breaks
- CD variation: ±12-20%
- Corner rounding
- LER
```

---

## 🎨 Calibre 색상 Scheme

```python
M1   = (255, 0, 0)      # Red
M2   = (0, 255, 0)      # Green
M3   = (0, 0, 255)      # Blue
M4   = (255, 255, 0)    # Yellow
M5   = (255, 0, 255)    # Magenta
VIA1 = (0, 255, 255)    # Cyan
VIA2 = (255, 255, 255)  # White
POLY = (255, 0, 255)    # Magenta
CONT = (255, 128, 0)    # Orange
```

---

## 📁 Dataset 구조

```
mto_final_dataset/
├── images/
│   ├── train/
│   │   ├── normal/
│   │   │   └── M1_MTO_sample00_TL.png      (256x256 RGB)
│   │   └── defective/
│   │       ├── critical/
│   │       │   └── VIA1_STACK_sample01_BR.png (missing patterns)
│   │       ├── major/
│   │       └── minor/
│   ├── val/
│   └── test/
├── annotations/
│   ├── train_annotations.json
│   ├── val_annotations.json
│   └── test_annotations.json
└── metadata/
    └── dataset_statistics.json
```

---

## 🔧 커스터마이징

### 특정 MTO 시나리오만 생성

`mto_realistic_generator.py` Line 48 수정:

```python
# 예: VIA1 관련만
MTO_SCENARIOS = [
    {'name': 'VIA1_MTO', 'layers': ['M1', 'VIA1'], ...},
    {'name': 'VIA1_STACK', 'layers': ['M1', 'VIA1', 'M2'], ...},
]
```

### Missing rate 조정

`deformation_engine.py` Line 586:

```python
# 현재: 20% missing
missing_rate=0.2

# 더 많이: 30%
missing_rate=0.3

# 더 적게: 10%
missing_rate=0.1
```

### 더 많은 Layer 추가

`mto_realistic_generator.py`에 추가:

```python
MTO_SCENARIOS.append({
    'name': 'M5_MTO',
    'layers': ['M5'],
    'description': 'M5 layer inspection'
})
```

---

## 💡 실제 사용 시나리오

### Scenario 1: M1 MTO 검사 학습

```bash
# M1 MTO shot만 생성
# mto_realistic_generator.py 수정하여 M1_MTO만 포함
# 100개 samples 생성

python dataset_builder.py \
  --input mto_realistic_patterns/ \
  --output m1_only_dataset \
  --samples 10

# → 400 images (100 clean x 10 variations x 4 corners)
```

### Scenario 2: VIA Misalignment 학습

```bash
# VIA 관련 시나리오만
# - VIA1_MTO, VIA1_STACK
# - VIA2_MTO, VIA2_STACK
# - VIA3_MTO, VIA3_STACK

# deformation_engine.py에서 via misalignment 강화
```

### Scenario 3: 전체 MTO Checklist 커버

```bash
# 현재 12가지 시나리오로 전체 커버
# 각 MTO point마다 데이터 확보
```

---

## 🔍 샘플 이미지 확인

```python
import cv2
import matplotlib.pyplot as plt

# M1 single layer
m1 = cv2.imread('mto_realistic_patterns/M1_MTO_sample00.png')
plt.imshow(cv2.cvtColor(m1, cv2.COLOR_BGR2RGB))
plt.title('M1 Layer Only (Red)')
plt.show()

# VIA1 stack (3 layers)
via1_stack = cv2.imread('mto_realistic_patterns/VIA1_STACK_sample00.png')
plt.imshow(cv2.cvtColor(via1_stack, cv2.COLOR_BGR2RGB))
plt.title('M1(Red) + VIA1(Cyan) + M2(Green)')
plt.show()

# Channel 분리
print("Red (M1):", via1_stack[:,:,2].sum())
print("Green (M2):", via1_stack[:,:,1].sum())  
print("Blue:", via1_stack[:,:,0].sum())
```

---

## 📈 ML Training 예제

```python
import torch
from torch.utils.data import Dataset, DataLoader
import cv2
import json

class MTODataset(Dataset):
    def __init__(self, annotation_file):
        with open(annotation_file) as f:
            self.annotations = json.load(f)
    
    def __getitem__(self, idx):
        ann = self.annotations[idx]
        
        # Load RGB image
        image = cv2.imread(ann['file_path'])
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
        
        # Labels
        label = 0 if ann['label'] == 'normal' else 1
        
        # MTO scenario (M1, VIA1, M2, ...)
        scenario = ann['file_path'].split('/')[2]  # Extract scenario name
        
        return {
            'image': image,
            'label': label,
            'severity': ann['severity'],
            'scenario': scenario,
            'defects': ann['defects']
        }

# Train per MTO scenario
train_dataset = MTODataset('mto_final_dataset/annotations/train_annotations.json')
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)

# 시나리오별 성능 분석 가능
for batch in train_loader:
    images = batch['image']      # [B, 3, 256, 256]
    labels = batch['label']      # [B]
    scenarios = batch['scenario']  # ['M1_MTO', 'VIA1_STACK', ...]
    
    # Scenario-specific training or evaluation
```

---

## ⚠️ 주의사항

### 1. RGB vs Grayscale
- **반드시 RGB로 로드**: `cv2.IMREAD_COLOR`
- Grayscale 변환하면 layer 정보 손실

### 2. Corner Size
- 기본: 256x256
- 너무 작으면 context 부족
- 너무 크면 training 느림

### 3. Dataset 크기
- 60 clean images x 5 samples x 4 corners = 1,200 images
- GPU 메모리 고려

---

## 🎯 다음 단계

1. ✅ **지금 바로**: `python mto_realistic_generator.py`
2. → **샘플 확인**: `mto_realistic_patterns/` 폴더 이미지 확인
3. → **Dataset 생성**: `python dataset_builder.py ...`
4. → **ML 모델 훈련**: PyTorch/TensorFlow
5. → **실제 MTO 데이터로 평가**
6. → **Fine-tuning**

---

## ❓ FAQ

**Q: 70-80개 layer를 어떻게 12개로?**
A: 12개는 **MTO 시나리오** (M1 MTO, VIA1 MTO, ...). 각 시나리오가 1-2개 실제 layer를 포함.

**Q: 실제 MTO와 차이는?**
A: 
- ✅ 비슷함: Layer 구성, 색상, defect type
- ❌ 다름: OPC shape, 실제 공정 variability

→ Bootstrap용으로 사용, 실제 데이터로 fine-tuning 필요

**Q: Calibre 색상이 다르면?**
A: `mto_realistic_generator.py` Line 16 `CALIBRE_COLORS` 수정

**Q: Missing pattern이 안 나오면?**
A: `deformation_engine.py` Line 586에서 확률 높이기:
```python
defect_type = random.choice([
    'missing_pattern', 'missing_pattern', 'bridging'  # missing 2배
])
```

---

**Last Updated:** 2024-12-23  
**Status:** MTO-Realistic, Production Ready

**핵심 차이점:**
- ❌ 기존: 7개 layer 한번에 섞음 (비현실적)
- ✅ 현재: 1-2개 layer만 (실제 MTO 프로세스)
- ✅ Calibre 색상, Missing pattern, Layer-by-layer
