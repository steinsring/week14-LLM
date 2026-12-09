# 어휘 × 파라미터 비교 · 5 epochs

모든 모델을 seed 42로 처음부터 학습했다. 기존 Basic 학습 결과를 덮어쓰지 않았다.
원본 프로젝트의 FP32 Attention·LayerNorm·GELU를 사용했다. 학습 데이터는 GPU에 올려 배치 전송 대기를 줄였다.

| 모델 | 실제 파라미터 | Epoch 5 val loss | Epoch 5 bits/byte |
| --- | ---: | ---: | ---: |
| v3000_p3m | 2,954,112 | 5.62683 | 1.97088 |
| v3000_p10m | 10,208,352 | 5.42383 | 1.89978 |
| v10000_p3m | 2,972,416 | 8.21051 | 2.22655 |
| v10000_p10m | 9,887,232 | 7.25885 | 1.96848 |

토큰당 loss/perplexity는 어휘가 다르면 직접 비교하지 않는다. 동일 검증 바이트 구간으로 계산한 bits/byte를 사용한다.
약 300만/1,000만 파라미터를 맞추기 위해 모델 폭·깊이도 달라졌다. 순수하게 어휘만 바뀐 실험은 아니다.
같은 에포크여도 업데이트 수, FLOPs, 바이트 단위 context는 다르다.
학습 loss는 처음 160개 윈도에서 eval 모드로 측정한다. 검증 loss는 공통 바이트 경계 뒤 전체 토큰을 평가한다.
원시 결과 JSON에는 epoch 0~5 loss, bits/byte, 생성문, 속도, 설정이 포함된다.
각 모델 폴더에는 epoch_1~5.pth, best.pth, optimizer를 포함한 latest.pth를 보존했다.

실행 예시 (CUDA PyTorch 환경, 새로운 출력 디렉터리를 지정):

```powershell
python tools/run_vocab_scale_5epochs.py --repo . --out data/vocab_scale_5epochs_reproduction
```

HTML은 데이터 내장 형식이다. 학습 명령은 JSON과 체크포인트를 만들며 HTML 갱신은 별도다.
