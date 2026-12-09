# REPORT — mini GPT LLM 구현

작성 기준: 2026-12-09. UTF-8 수정 후 노트북을 처음부터 재실행했다. 개인 브랜치 `ljm`의 코드와 `gpt-lab.ipynb` 실행 결과를 기준으로 작성했다. 팀 정보와 동료 리뷰 내역은 확인 후 보완해야 한다.

## 0. 반·팀원

| 반 | 팀명 | 팀원 | 구현·리뷰 방식 |
|---|---|---|---|
| 302 | 6팀 | 이종민, 이상민, 안도현 | 코어타임에서 각자 이해한 내용 공유 |

## 1. 전체 흐름

NSMC 영화 리뷰를 UTF-8 바이트로 바꾸고, BPE에서 학습한 병합 순서에 따라 토큰 ID로 인코딩한다. ID는 어휘 항목을 찾는 번호이며 숫자의 크기 자체가 의미나 순서를 나타내지는 않는다.

Dataset은 토큰열을 일정 길이로 자르고, 입력보다 한 칸 뒤의 토큰열을 정답으로 만든다. DataLoader는 이 쌍을 배치로 묶는다. GPT는 토큰 임베딩과 위치 임베딩을 더한 뒤 TransformerBlock을 통과시킨다. Causal attention은 각 위치가 자신과 앞쪽 토큰만 참고하게 한다.

마지막 정규화 출력은 위치별 문맥 벡터다. `out_head`는 이를 어휘 수만큼의 점수인 logits로 바꾼다. 학습에서는 모든 위치의 logits와 다음 토큰 정답을 비교한다. 생성에서는 마지막 위치의 점수로 다음 토큰 하나를 선택하고 원래 입력 뒤에 붙인다.

분류에서는 `out_head`를 부정·긍정 두 점수를 내는 층으로 교체한다. `last_token_logits` 내부에서 GPT를 실행하고, 각 리뷰의 마지막 non-pad 위치만 선택한다. 이 점수와 리뷰 라벨을 비교해 분류 loss를 계산한다.

| 단계 | 대표 shape | 의미 |
|---|---|---|
| input / target | `(B, T)` / `(B, T)` | 각 위치의 입력 ID와 다음 토큰 정답 ID |
| 토큰 + 위치 임베딩 | `(B, T, C)` | 위치 정보가 더해진 토큰 벡터 |
| head별 Q·K·V | `(B, H, T, D)` | `C = H × D`로 나눈 특징 |
| attention weight | `(B, H, T, T)` | 각 query 위치가 key 위치를 참고하는 비중 |
| GPT logits | `(B, T, V)` | 각 위치의 후보 토큰 점수 |
| 분류 모델의 전체 출력 | `(B, T, 2)` | 각 위치의 부정·긍정 점수 |
| 마지막 non-pad 선택 | `(B, 2)` | 리뷰마다 하나씩 선택한 분류 점수 |

`B`는 배치 크기, `T`는 토큰 길이, `C`는 임베딩 차원, `H`는 head 수, `D`는 head별 차원, `V`는 어휘 크기다.

## 2. 핵심 구현

### 2.1 BPE (`get_pair_counts`, `merge_pair`, `train`)

인접한 두 ID를 튜플로 묶어 빈도를 센다. 병합은 왼쪽부터 진행하고, 일치하는 pair를 새 ID 하나로 바꾼 뒤 두 칸을 이동한다. 따라서 `[5, 5, 5]`에서 `(5, 5)`를 병합하면 `[99, 5]`가 되며 원소를 겹쳐 사용하지 않는다.

학습 루프는 가장 자주 나온 pair를 선택한다. 빈도가 같으면 작은 ID pair를 고른다. 새 ID는 현재 vocabulary 길이로 정하고, 두 토큰의 바이트를 이어 붙여 등록한 뒤 `merges`에 순서를 기록한다. 목표 어휘 크기에 도달하거나 최고 빈도가 2 미만이면 멈춘다.

특수 ID는 0~3, 기본 바이트 ID는 4~259, 병합 ID는 260부터 시작한다. 한글 토큰 하나가 완성된 문자가 아닐 수도 있으므로 decode는 바이트를 합친 뒤 수행한다. Smoke vocabulary는 직접 학습했고, Light는 제공된 vocabulary를 불러 사용했다.

### 2.2 Dataset (`GPTDatasetV1`)·Embedding

시작 위치를 stride만큼 이동하면서 입력과 한 칸 뒤 정답을 만든다. target의 마지막 토큰까지 존재해야 하므로 시작 범위의 끝은 `len(token_ids) - max_length`다. 노트북에서 `input[1:] == target[:-1]`가 참인지 확인했다.

`tok_emb`는 ID를 학습 가능한 벡터로 바꾸고, `pos_emb`는 위치를 표현한다. 같은 ID라도 다른 위치에서는 두 임베딩을 더한 결과가 달라진다. 노트북에서 같은 토큰 ID 7의 위치별 합성 벡터가 같지 않음을 확인했다.

### 2.3 Attention (single-head, causal multi-head)

Day 4 함수는 Q와 K의 마지막 두 축을 이용해 점수를 계산한다. 미래 위치는 softmax 전에 `-inf`로 가린다. 점수를 head 차원의 제곱근으로 나누고 마지막 축으로 softmax를 적용한 뒤 V의 가중합을 구한다. 반환하는 attention weight는 dropout 전 값이고, 문맥 벡터를 계산할 때만 dropout을 적용한다.

Multi-head에서는 projection 결과 `(B, T, d_out)`을 먼저 `(B, T, H, D)`로 나눈 다음 head 축을 앞으로 옮긴다. 곧바로 `(B, H, T, D)`로 view하면 토큰과 head 소속이 섞일 수 있다. 계산 후에는 축을 다시 돌리고 `contiguous().view(...)`로 head를 합친 뒤 `out_proj`로 정보를 섞는다.

mask는 입력 길이만큼 잘라 사용한다. `causal_mask=False`이면 Day 4 함수에 mask를 전달하지 않으며, dropout 전달 여부는 이 옵션과 별개다. attention weight 반환 여부는 `return_attention_weights`로 결정한다.

### 2.4 Block·GPT (LayerNorm, FeedForward, TransformerBlock, GPTModel, `calc_loss_batch`, generation)

LayerNorm은 토큰별 마지막 feature 축에서 평균과 분산을 계산한다. 분산은 `unbiased=False`로 구하고, 정규화한 결과에 학습 가능한 scale과 shift를 적용한다. FFN은 차원을 4배 확장한 뒤 GELU를 적용하고 원래 크기로 줄인다.

TransformerBlock은 정규화 후 attention을 적용하는 경로와 정규화 후 FFN을 적용하는 경로를 가지며, 두 경로 모두 shortcut을 더한다. attention은 토큰 사이 정보를 섞고, FFN은 각 토큰을 독립적으로 변환한다.

GPT의 위치 인덱스는 입력과 같은 device에 만든다. `calc_loss_batch`는 logits를 `(B×T, V)`, target을 `(B×T,)`로 펼쳐 각 위치의 점수와 정답을 대응시킨다. `cross_entropy`에는 softmax를 따로 적용하지 않은 logits를 전달한다. loss는 기본적으로 모든 위치의 평균이다.

생성에서는 매번 `idx[:, -context_size:]`만 모델에 넣는다. 원래 `idx`는 유지하며 선택한 다음 ID를 뒤에 붙인다. 기울기 계산은 `no_grad()`로 끈다. 학습에서는 `zero_grad()`로 이전 기울기를 지운 뒤 loss, `backward()`, `step()` 순서로 처리한다. 역전파는 기울기를 계산하고 optimizer가 가중치를 갱신한다.

### 2.5 분류 (`prepare_for_classification`, `last_token_logits`)

모든 파라미터를 먼저 동결한 뒤 `out_head`를 `Linear(emb_dim, 2)`로 교체한다. 새 출력층, 마지막 TransformerBlock, `final_norm`만 학습한다. 새 Linear는 기존 출력층과 같은 device에 배치한다.

리뷰는 오른쪽에 pad ID 0을 채워 길이를 맞춘다. `last_token_logits`는 모델의 전체 출력을 얻은 뒤 non-pad 개수에서 1을 뺀 위치를 선택한다. 모두 pad인 경우에는 위치 0을 사용한다. 이 방식은 오른쪽 padding을 전제로 한다.

실제 호출은 DataLoader의 배치와 모델을 `last_token_logits`에 전달하고, 함수 내부에서 `model(input_batch)`를 실행하는 순서다. 이후 마지막 유효 위치의 두 점수를 골라 반환한다. 분류 정답은 다음 토큰 ID가 아니라 리뷰의 부정 0·긍정 1 라벨이다.

## 3. 검증 결과

### 전체 테스트와 tensor 흐름

검증 명령은 다음과 같다. 개념 질문은 출력만 하므로 이해 여부는 별도로 점검해야 한다.

```powershell
python -X utf8 tools/selfcheck.py --all
```

- 전체 테스트: **84개 통과**. [실제 실행 출력](docs/report-assets/selfcheck-all.txt)에 전체 결과와 shape trace를 저장했다.
- Smoke shape trace: 입력 `(2, 8)` → 임베딩·두 블록·최종 정규화 `(2, 8, 64)` → logits `(2, 8, 300)`.
- Smoke 파라미터 수: **140,160개**.
- 노트북 전체 재실행: `gpt-lab` 커널에서 코드 셀 44개를 순서대로 실행했다. cell error와 `UnicodeDecodeError`는 없었다. 이후 Basic을 활성화해 필요한 준비 셀과 Basic 셀을 별도로 실행했다. Smoke·Light 결과는 유지했다.

### 초기 loss·causal mask·gradient

| 검증 | 조건·관찰 결과 | 해석 |
|---|---|---|
| 초기 loss | Smoke, `V=300`, 관측 5.861 / `ln(300)=5.704` | 초기 후보 분포가 대략 균등한 수준인지 확인 |
| tiny-batch overfit | Smoke, 무작위 입력·정답 `(2, 8)`, AdamW `lr=3e-3`, 200회 갱신, 5.7183 → 0.0030 | 계산 graph와 gradient 연결 확인. 일반화 성능 평가는 아님 |
| causal mask | weight `(1, 2, 5, 5)`, mask 적용 시 대각선 위쪽이 0, 해제 시 미래 위치에도 비중 존재 | 미래 정보 차단 여부 확인 |
| 미래 입력 변경 | 위치 5 이후 입력을 바꿔도 위치 0~4 출력 동일 | causal 동작의 불변조건 확인 |
| LayerNorm | 출력 feature 평균 약 0, 표준편차 약 1, `nn.LayerNorm`과 일치 | 정규화 축과 분산 계산 확인 |
| FFN·MHA 비교 | 위치 0 변경 시 FFN의 나머지 위치는 동일, MHA는 달라짐 | 토큰 사이 정보를 섞는 모듈 구분 |
| Block gradient | Q projection·FFN 첫 Linear의 gradient norm이 0보다 큼 | 두 경로가 역전파에 연결됨 |
| greedy context 제한 | prompt 길이 4 → 생성 후 44, context 32 | 누적 출력 길이와 모델 입력 window를 구분 |
| 분류 padding 불변성 | 같은 리뷰에 pad 2개·8개를 붙여도 마지막 non-pad 출력은 동일. `[:, -1, :]`은 달라짐 | padding 위치를 분류에 사용하지 않아야 함 |

## 4. 규모별 실행

### 환경과 설정

Windows 로컬 CPU, conda `gpt-lab`, Python 3.12.16, PyTorch 2.15.0+cpu에서 실행했다. 기본 seed는 42이며 tiny-batch 실험은 0이다. 사전 학습 원문은 train 1,378,687자, validation 121,314자다.

| 규모 | vocab | context | emb_dim | head / block | parameter 수 | batch | epoch / optimizer step | 실행 범위 | train loss 변화 | validation loss 변화 |
|---|---:|---:|---:|---|---:|---:|---|---|---|---|
| Smoke | 300 | 32 | 64 | 4 / 2 | 140,160 | 4 | 1 / 67 | train 5,000자·270 window, val 1,000자·55 window | 5.750 → 4.556 | 5.802 → 4.434 |
| Light | 1000 | 64 | 128 | 4 / 2 | 660,224 | 8 | 5 / 800 | train 100,000자·1,282 window, val 10,000자·128 window | 7.058 → 5.440 | 7.064 → 5.633 |
| Basic | 3000 | 128 | 192 | 6 / 4 | 2,954,112 | 16 | 2 / 784 | train 전체 1,378,687자·6,281 window, val 전체 121,314자·557 window | 8.156 → 6.759 | 8.162 → 6.805 |

표의 loss 끝값은 마지막 평가 시점이다. Smoke는 step 60, Light는 step 700, Basic은 step 600에서 측정했다. 전체 학습 마지막 step의 loss로 해석하지 않는다. 세 규모 모두 stride를 context와 같게 설정했고, train DataLoader는 `drop_last=True`를 사용했다.

Smoke는 AdamW `lr=1e-3`, Light·Basic은 `lr=3e-4`를 사용했다. 공통 weight decay는 0.1, gradient clip은 1.0이다. 평가 간격·배치 수는 Smoke 20 step·3 batch, Light 100 step·5 batch, Basic 200 step·10 batch다. dropout은 Smoke 0.0, Light·Basic 0.1이다.

Basic은 `RUN_BASIC = True`로 바꾸고, BPE vocabulary 학습·전체 텍스트 인코딩·2 epoch 사전 학습을 완료했다. vocabulary와 checkpoint는 `data/nsmc_bpe_vocab_basic.json`, `data/basic_ckpt.pth`에 저장했다. [Basic 실행 출력](docs/report-assets/basic-run.txt)에 평가값과 생성 예시를 기록했다. Basic backbone의 감성 분류는 실행하지 않았다.

Basic 전체 실행은 약 5,144초(약 86분)가 걸렸다. BPE 학습은 3,009초, 데이터 인코딩은 1,204초였고, 나머지는 커널 준비·모델 학습·평가·생성·저장 등에 사용했다. 이 실행은 로컬 CPU 기준이며, 병합 진행률은 기록하지 않아 BPE 실행 중 남은 시간을 계산하지 못했다.

### Loss curve와 생성

![Smoke 학습·검증 loss](docs/report-assets/loss-smoke.png)

![Light 학습·검증 loss](docs/report-assets/loss-light.png)

![Basic 학습·검증 loss](docs/report-assets/loss-basic.png)

곡선은 이번 노트북 실행에서 저장했다. 가로축의 epoch 값은 제공된 노트북에서 균등 배치한 표시이며, 실제 평가 시점은 위에 적은 step으로 확인한다. 데이터·어휘·context·모델 크기가 동시에 달라 직접적인 성능 우열 실험은 아니다.

완료한 가장 큰 규모는 Basic이다. prompt는 `이 영화는`, 생성 방식은 greedy(`temperature=0.0`), 새 토큰 수는 40이다. 저장된 생성 결과는 다음과 같다.

> 이 영화는 잘한 느낌을 보고 그려운거운거운가...이 아니라, 이것은 이지.
> 정말 재미있다. 그려한건, 이것이면 이것은거

학습량이 작고 반복되는 토큰이 많아 자연스러운 문장이 나오지 않았다. byte-level vocabulary는 모든 입력 바이트를 표현하지만, 생성된 바이트열이 항상 유효한 UTF-8 문자열이라는 보장은 없다. 생성 출력의 `�`와 selfcheck 프로세스의 인코딩 오류는 별개다.

### Basic 이어 학습과 현재 저장 상태

최초 2 epoch 결과를 커밋한 뒤 목표를 총 5 epoch로 늘려 이어 학습했다. 기존 vocabulary를 재사용했고, 처음 생성한 인코딩 캐시는 train 804,021개·validation 71,350개의 토큰 ID를 저장한다. 생성 시간은 각각 1,102.9초·87.3초였다. 원문·어휘·병합 순서의 fingerprint가 같은 경우 encode를 건너뛴다.

**최신 checkpoint는 총 4 epoch·1,568 optimizer step까지 저장됐다.** 5번째 epoch의 추가 구간 step 1,000에서 train loss 5.431, validation loss 5.690까지 기록됐지만 실행 완료 기록은 없으며, 이 중간 수치는 저장된 4 epoch 모델의 평가값이 아니다. 사용자 요청에 따라 복구·추가 학습을 중단하고 현재 저장 상태를 보존했다. 위 규모별 표의 Basic 수치는 최초 2 epoch 실행 결과다.

- 최신 모델·optimizer: `data/basic_ckpt.pth` (`completed_epochs=4`)
- 최초 2 epoch 모델 백업: `data/basic_2epoch_ckpt.pth`
- 이어 학습 [부분 실행 로그](docs/report-assets/basic-continued-partial.txt)와 [저장 상태](docs/report-assets/basic-continuation-status.json)
- 토큰 캐시·이어 학습 보조 코드 검증 포함 전체 테스트: **88개 통과** (기존 84개 + 추가 4개)
- 사용자 요청에 따라 Basic vocabulary·두 캐시·두 checkpoint는 Git 추적 대상에 포함했다.

### 감성 분류

| 항목 | Smoke backbone | Light backbone |
|---|---|---|
| 사전 학습 checkpoint | `data/smoke_ckpt.pth` | `data/light_ckpt.pth` |
| train / validation 리뷰 | 2,000 / 500 | 4,000 / 800 |
| max_length | 32 | 64 |
| epoch / optimizer step | 2 / 250 | 3 / 750 |
| train / validation batch | 16 / 64 | 16 / 64 |
| 학습 가능 / 전체 parameter | 50,050 / 121,090 | 198,402 / 532,482 |
| 관측 train loss | 0.700 → 0.691 | 0.797 → 0.480 |
| 관측 validation loss | 0.732 → 0.699 | 0.848 → 0.712 |
| 마지막 epoch train 정확도 | 55.00% | 67.50% |
| 마지막 epoch validation 정확도 | 49.69% | 56.25% |

분류 optimizer는 AdamW `lr=5e-4`, weight decay 0.1이다. 평가 간격은 50 step, `eval_iter=5`다. **정확도는 train 80개·validation 320개를 평가한 관측값**이며 전체 train·validation 데이터의 정확도가 아니다. test 데이터 전체 정확도도 측정하지 않았다. loss 역시 평가 loader의 앞 5개 batch 평균이다.

Light의 validation 정확도는 epoch 2에서 56.56%, epoch 3에서 56.25%였다. train 정확도가 올라도 validation 성능이 계속 오르지는 않았다. 이 관찰만으로 높은 분류 성능이나 최적 epoch를 확정할 수 없다.

| Light 예측 예시 | 정답 | 예측 |
|---|---|---|
| 개재미없다. 감독의 연출력의 한계 | 부정 | 긍정 |
| 이제서야 보게된 대 명작 연출미가 정말 훌륭하다!!!!!!!! | 긍정 | 긍정 |
| 소주미라클을 만들어라 | 부정 | 부정 |
| 귀여운 캐릭터들도 많이 나와서 보러 가야 겠어요.. | 긍정 | 긍정 |
| 블랙 코미디가 싫어요. | 부정 | 부정 |

### 선택 심화: temperature·top-k

동일 logits `[3.0, 2.0, 1.0, 0.5, 0.1, -1.0]`에서 temperature만 바꿔 softmax를 비교했다. 가장 큰 항목의 확률은 `T=0.2`에서 약 0.993, `T=1.0`에서 약 0.603, `T=2.0`에서 약 0.380이었다. 낮은 temperature는 큰 점수에 더 집중하고 높은 값은 분포를 완만하게 했다.

Light 모델에서도 같은 prompt·seed 0·40개 새 토큰 조건으로 greedy, `T=0.8`, `T=0.8, top_k=20`을 실행했다. 결과 문자열은 노트북 마지막 관찰 셀에 저장했다. 생성 방식에 따라 문장은 달라졌지만, 이 한 번의 비교로 문장 품질 개선을 입증하지는 못했다.

## 5. 오류와 해결

| 증상 | 최소 입력·관찰 | 원인·처리 | 검증·남은 한계 |
|---|---|---|---|
| head를 합친 뒤 과거 출력이 달라지는 문제 | `(B, H, T, D)`의 결과를 바로 view | 결합 전 `transpose(1, 2)`로 토큰 축을 복원해야 함. 이후 `contiguous().view(...)` 적용 | MHA head·causal·projection 테스트 통과 |
| transpose 후 view 오류 | `(2, 3, 4, 5)` tensor를 전치한 뒤 view | stride가 연속 배치와 달라짐. `contiguous()` 후 view | 노트북에서 연속성 False, view 오류, 보정 후 `(2, 4, 15)` 확인 |
| selfcheck 출력의 `UnicodeDecodeError: 'cp949'` | 노트북 helper에서 subprocess 출력 읽기 | 자식 Python은 UTF-8 모드·출력으로 실행하고 부모는 `encoding='utf-8'`로 읽도록 통일. `tools/selfcheck.py` 내부 pytest 실행에도 적용 | 수정 후 코드 셀 44개 재실행, selfcheck 전체 84개 통과, 인코딩 예외 없음 |
| 테스트 임시 폴더 접근 거부 | pytest의 `tmp_path` 설정 단계에서 WinError 5 | 실행 권한 문제. 코드 실패와 구분하고 권한을 허용한 실행으로 재검증 | 전체 84개 테스트 통과 |
| 한글 조각 decode에 `�` 표시 | byte 단위로 잘린 window·개별 merge token | 토큰 경계가 UTF-8 문자 경계와 다를 수 있음. 완전한 원문 round-trip으로 tokenizer를 확인 | 원문 round-trip 통과. 생성 바이트열의 문법적 유효성은 별도 문제 |
| padding 길이에 따라 분류 결과가 바뀜 | 같은 문장에 pad 2개·8개 추가 | 마지막 물리적 위치 대신 마지막 non-pad 위치 선택 | 두 길이의 선택 결과가 `allclose=True` |

오류 표에는 대화·노트북에서 확인한 문제와 관찰 실험을 함께 기록했다. 실행 기록이 없는 수정 전 loss나 실패 테스트 개수는 추가하지 않았다.

## 6. 참고와 AI 사용

교재는 『밑바닥부터 만들면서 배우는 LLM』의 토큰화·attention·GPT·학습·분류 관련 범위를 참고했다. 코드의 출발점은 [과제 저장소](https://github.com/krafton-jungle/gpt-lab-v2), 교재 코드는 [한국어 교재 저장소](https://github.com/rickiepark/llm-from-scratch)다. 데이터는 [NSMC](https://github.com/e9t/nsmc)의 영화 리뷰이며 라이선스는 CC0 1.0이다.

| 출처 | 질문·참고 내용 | 먼저 시도한 것 | 검증 방법 |
|---|---|---|---|
| AI·교재·docstring | BPE pair count·중복 없는 병합·동률 처리 | `zip`, 딕셔너리 누적, 인덱스 이동으로 작성한 코드 제시 | 작은 pair 입력·병합 순서·원문 round-trip·BPE 테스트 |
| AI·교재 | QKV projection, head 분리, view·transpose·contiguous, out_proj | 작성한 MHA forward를 제시하고 반환 방식·mask 동작 질문 | head별 계산, 미래 입력 변경, gradient 테스트 |
| AI | logits와 target의 flatten, cross entropy, zero_grad·backward·step의 역할 | 직접 작성한 loss 코드와 tensor 차원 질문 | 수동 cross entropy 비교·초기 loss·tiny-batch overfit |
| AI·교재 | 출력층 교체, 동결 범위, 마지막 non-pad 선택 | 현재 finetune 코드와 함수 호출 관계 확인 | 분류 단위 테스트·padding 길이 비교·Smoke/Light 분류 |
| AI 이미지 도식 | tensor·학습 호출·분류 흐름 시각화 | 원소 소속·화살표·함수 내부 호출의 잘못된 표현을 지적 | 코드와 shape를 대조하고 수정. 도식 자체를 구현 정답으로 취급하지 않음 |
| AI 문서 지원 | REPORT 초안·실행 결과 정리·인코딩 수정 | 현재 코드와 실행된 노트북 출력 제공 | 전체 selfcheck·노트북 재실행 결과·저장 그래프 대조 |

`HINTS.md`를 실제로 연 단계와 동료 리뷰 내용은 현재 기록에서 확인하지 못했다. 제출 전에 사용 여부를 확인해 보완해야 한다. AI 설명을 받았다는 사실만으로 스스로 설명할 수 있음을 입증하지는 않으므로 selfcheck 개념 질문은 별도로 답해야 한다.

토큰 캐시 저장·무효화 검사와 checkpoint의 완료 epoch 기록은 AI가 보조 코드로 추가했다. 핵심 TODO 계산은 변경하지 않았으며, 새 보조 동작은 캐시 HIT·입력 변경·어휘 변경·optimizer 복원 테스트로 확인했다.

## 7. 회고

### 정리한 개념

토큰 ID는 임베딩을 찾는 인덱스이고, 문맥을 담는 값은 projection과 attention을 거친 벡터다. head를 나누는 작업은 토큰을 다른 토큰과 섞는 일이 아니며, 축을 바꾸기 전후에 같은 원소의 소속이 유지되는지 확인해야 한다.

다음 토큰 학습과 문장 분류는 같은 backbone을 사용하지만 정답과 출력 위치가 다르다. 전자는 모든 위치의 다음 토큰 ID를 맞히고, 후자는 리뷰 하나의 마지막 유효 위치에서 부정·긍정 라벨을 맞힌다. flatten은 이 대응을 유지한 채 loss 함수가 받는 모양으로 바꾸는 단계다.

### 남은 질문

- 작은 Light 모델에서 반복 생성과 낮은 분류 정확도에 데이터 양·학습량·vocabulary가 각각 얼마나 영향을 주는가?
- 현재 일부 층 학습과 전체 미세 튜닝을 같은 조건에서 비교하면 validation loss와 gradient가 어떻게 달라지는가?
- Basic의 학습량을 늘리거나 한 설정만 바꿨을 때 반복 생성과 validation loss가 어떻게 달라지는가?

### 다시 구현할 때 확인할 것

작은 입력에서 토큰 순서와 mask를 먼저 확인하고, shape뿐 아니라 값의 불변조건·gradient까지 검사한다. loss는 마지막 학습 step과 마지막 평가 step을 구분하고, 정확도에는 실제 평가한 데이터 수를 함께 기록한다. 단위 테스트 통과, 노트북 실행 완료, 문장 품질·분류 성능을 각각 다른 확인 항목으로 다룬다.
