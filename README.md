# Mini GPT


<p align="center">
  <img src="img/step_lab_token_flow_fast.gif" width="720" alt="Mini GPT 토큰 처리 흐름">
</p>

---
<p align="center">
  <img src="image.png" width="600" alt="Basic 학습 완료 기록">
</p>

<p align="center">
  <img src="image-1.png" width="280" alt="학습 실행 소감">
</p>
---

## 1. Causal Attention과 SDPA 비교

미래 토큰을 가리는 세 가지 구현 방식을 **배치 4, 헤드 8, 헤드 차원 32, 입력 길이 2,048** 조건에서 비교했다. 측정 시간은 순전파와 역전파를 모두 포함한다.

| 방식 | 구현 |
| --- | --- |
| ① buffer 자르기 | 미리 만든 마스크를 현재 입력 길이만큼 잘라서 사용 |
| ② 매번 생성 | 계산할 때마다 현재 입력 길이에 맞는 마스크를 생성 |
| ③ SDPA | PyTorch의 `scaled_dot_product_attention(..., is_causal=True)` 사용 |

> **핵심 결과**: 입력 길이 2,048 조건에서 **SDPA**는 `buffer 자르기`보다 약 **3.7배 빨랐고** 최대 메모리는 약 **94.7% 적게 사용**했다. 입력 길이 128~2,048 구간 전체에서도 SDPA가 실행 시간은 가장 짧고 메모리 사용량은 가장 적었다.

### 마스크 생성과 재사용

<p align="center">
  <img src="img/causal_mask_slice-1.png" width="680" alt="미리 만든 마스크를 입력 길이만큼 잘라 쓰는 구조">
</p>

| 입력 길이 `T = 128` | 입력 길이 `T = 2,048` |
| :---: | :---: |
| <img src="img/image-3.png" width="400" alt="T=128 마스크 준비 10,000회 총시간"> | <img src="img/image-4.png" width="400" alt="T=2048 마스크 준비 10,000회 총시간"> |

- **마스크 단독 비용과 전체 비용**: 마스크만 반복해서 준비할 때는 재사용이 빠르다. 다만 Attention 전체에서는 큰 행렬 계산 비용이 대부분을 차지한다.
- **`bool` 저장**: boolean 마스크는 `-inf`를 넣을 위치를 표시한다. 처음부터 `bool`로 저장해 두면 계산할 때마다 형변환할 필요가 없다.

### SDPA 속도와 메모리

<p align="center">
  <img src="img/causal_lower_tri.gif" width="360" alt="하삼각 타일 단위로 처리하는 Causal Attention">
</p>

SDPA(Scaled Dot-Product Attention)는 Attention 계산 전체를 함수 호출 한 번으로 처리한다.

- **자동 마스킹**: `is_causal=True`로 미래 토큰을 가린다. 별도의 마스크 행렬을 만들 필요가 없다.
- **메모리 절약**: `FlashAttention` 같은 커널을 선택하면 큰 중간 행렬을 통째로 저장하지 않고 타일 단위로 처리한다.

| 전체 실행 시간 (순전파 + 역전파) | 계산 중 최대 메모리 (Peak) |
| :---: | :---: |
| <img src="img/image-6.png" width="400" alt="입력 길이별 Attention 실행 시간"> | <img src="img/image-5.png" width="400" alt="입력 길이별 계산 중 최대 메모리"> |

- **최대 메모리(Peak)**: 계산 중 필요한 중간 행렬까지 포함한다. SDPA는 이 임시 메모리를 크게 줄인다.
- **계산 후 메모리**: 역전파와 gradient 해제 뒤에는 공통 입력만 남아 사용량이 비슷하다. 마스크를 재사용하면 보관 중인 마스크만큼 더 남는다(길이 2,048의 `bool` 마스크 기준 **4 MiB**).

---

## 2. 어휘 크기와 파라미터 배분 비교

같은 원문으로 네 모델을 처음부터 **5에포크** 학습했다. 전체 파라미터 수에는 임베딩과 출력층도 포함한다.

| 어휘 | 전체 파라미터 | 임베딩＋출력층 비중 | 검증 bits/byte ↓ |
| --- | ---: | ---: | ---: |
| 3,000 · Basic | 2,954,112 | 39% | 1.971 |
| 3,000 | 10,208,352 | 20% | **1.900** |
| 10,000 | 2,972,416 | 86% | 2.227 |
| 10,000 | 9,887,232 | 52% | 1.968 |

### 학습 곡선

<p align="center">
  <img src="img/image-10.png" width="800" alt="모델별 Train·Validation loss">
</p>

### 같은 입력의 생성 결과

<p align="center">
  <img src="img/image-11.png" width="800" alt="동일 프롬프트의 모델별 생성 결과">
</p>

같은 프롬프트에서 greedy 방식으로 최대 40개 토큰을 생성했다. 생성 예시는 반복과 문맥 연결을 살피는 용도이고 성능 비교는 검증 지표와 함께 본다.

### 파라미터 배분

<p align="center">
  <img src="img/gpt-parameter-allocation-minimal.png" width="800" alt="네 모델의 임베딩·출력층과 계산 부분 파라미터 비중">
</p>

- **어휘 10,000 · 300만**: 임베딩과 출력층이 대부분을 차지해 문맥을 처리하는 Transformer 용량이 줄었다.
- **어휘 3,000 · 1,000만**: Transformer에 쓸 수 있는 파라미터가 가장 많았고 이번 실험에서 `bits/byte`가 가장 낮았다.
- **지표 비교 기준**: 어휘 크기가 다르면 토큰당 loss를 직접 비교하기 어렵다. **같은 검증 원문 기준 `bits/byte`**로 보면 10,000 · 1,000만은 Basic과 비슷했다.

> **해석 시 유의점**: 파라미터 예산을 맞추면서 모델 폭과 깊이도 달라졌다. 5에포크 업데이트 횟수도 어휘 3,000은 **1,960회**, 10,000은 **1,500회**라 어휘 크기만의 효과로 단정할 수 없다.

bits/byte: **원문 1바이트를 예측하는 데 필요한 평균 정보량**으로, 낮을수록 원문을 더 잘 예측했다는 뜻이다.

- **사용하는 이유**: 같은 문장도 어휘 사전에 따라 토큰 개수가 달라져 토큰당 loss를 직접 비교하기 어렵다.

