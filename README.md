# AIAD_weather

천리안 2A호(GK2A) 위성의 구름 분석 영상으로 다음 장면을 예측하는 프로젝트입니다.
몇 시간 동안의 구름 영상을 보고, 그다음 몇 시간의 구름 모양을 그려 내는 것이 목표입니다.

- 기간: 2022.09 ~ 2022.11
- 인원: 3명 (PBL 팀 프로젝트)
- 환경: Python, TensorFlow/Keras, PyTorch, Google Colab

## 데이터

기상청 위성 자료 API에서 시각별 NetCDF 파일을 받습니다.

- `cld` : 구름 분석 (주로 사용)
- `ir096` : 적외 9.6μm 영상. `conversion_table/IR096_con_bt.txt`로 휘도온도 변환
- `vi004` : 가시 영상

한반도 영역에서 200×200 픽셀을 잘라 64×64로 줄였습니다.
하루 24장(1시간 간격)을 한 시퀀스로 묶어 `(시퀀스 수, 24, 64, 64, 1)` 배열로 저장합니다.
2021년 1년치는 359일, 시퀀스 359개입니다.

## 전처리 순서

| 순서 | 노트북 | 하는 일 |
|---|---|---|
| 1 | `URL_API_Downloader` | 기간·채널을 정해 NetCDF 일괄 다운로드 (요청이 많으면 1분 쉬고 재시도) |
| 2 | `nctopng`, `NCCAtopng` | NetCDF → PNG |
| 3 | `cutPNG`, `resize_png` | 한반도 영역 200×200 자르기 → 64×64 축소 |
| 4 | `png_tonpy` | 하루 단위로 묶어 npy 저장 |
| - | `NCtonpytrans` | 2~4를 PNG 없이 NetCDF에서 바로 npy로 |

`202201log.txt`, `202205log.txt`는 다운로드할 때 남긴 요청 기록입니다.

## 모델

Keras 예제 [Next-frame video prediction with Convolutional LSTMs](https://keras.io/examples/vision/conv_lstm/)의 구조를 가져와 위성 데이터에 맞췄습니다.

- ConvLSTM2D 3층 + Conv3D 출력층, 파라미터 약 75만 개
- 입력은 앞 장면, 정답은 한 칸씩 밀린 다음 장면
- 손실 함수 binary crossentropy, Adam, EarlyStopping(patience 10), ReduceLROnPlateau
- 검증용은 데이터의 뒤쪽 10%로 고정

`Convlstm_model_generator`는 필터 수·커널 크기·배치 크기를 바꿔 가며 모델을 여러 개 저장하고, `Convlstm_model_validator`로 비교합니다.

## 실험 결과

| 노트북 | 데이터 | 에폭 | train loss | val loss |
|---|---|---|---|---|
| `convlstm1year` | 2021년 1년치, 시퀀스 359개 × 24장 | 42 | 0.098 | 0.126 |
| `convlstm2분간격학습` | 2분 간격 영상 | 16 | 0.132 | 0.548 |
| `convlstm2day` | 2일치, 시퀀스 16개 × 48장 | 11 | 0.674 | 0.693 |

1년치 모델의 예측 예시 (위: 실제, 아래: 예측, 앞 10장을 보고 뒤 10장을 예측)

![예측 예시](images/convlstm1year_pred.png)

- 1년치 데이터에서만 loss가 꾸준히 내려갔습니다.
- 2분 간격은 train loss만 내려가고 val loss는 그대로라 과적합으로 보입니다.
- 2일치는 처음 값에서 거의 움직이지 않았습니다. 데이터가 너무 적습니다.
- 예측은 처음 1~2장은 실제와 비슷하지만, 뒤로 갈수록 흐려지고 어두워집니다.

## 한계

- 비교 기준이 없습니다. "다음 장면 = 지금 장면" 같은 단순한 예측과 비교하지 않아서, val loss 0.126이 좋은 값인지 판단할 수 없습니다.
- 손실 함수가 데이터에 맞지 않습니다. 구름 영상은 밝기 값인데 예제를 따라 binary crossentropy를 썼고, MSE나 SSIM으로는 평가하지 않았습니다.
- 해상도가 낮습니다. 64×64로 줄이면서 작은 구름은 거의 사라집니다.
- 여러 장을 이어서 예측하지 못합니다. 예측한 장면을 다시 입력으로 넣기 때문에 오차가 쌓여 뒤로 갈수록 흐려집니다.
- 모델 구조는 Keras 예제를 거의 그대로 썼고, 직접 바꾼 것은 데이터와 학습 설정입니다.

## 기타 실험

- `lstmdd` : 지상 관측 자료(기온, 습도, 풍속, 기압)로 LSTM 예측 연습
- `gan_test_jj`, `Climate_Change_Prediction_DCGAN`, `custom_gan_*` : GAN으로 다음 장면을 만들어 보는 실험
