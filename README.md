# CVAE 기반 MNIST 이미지 생성 모델

## 1. 초반 설정
```
pip install torch torchvision
pip install lightning
pip install gradio
```

## 2. 모델 학습
- 가운데에 있는 CNN과 MLP 전환 코드를 사용해 두 구조 모두 학습 가능
```
python train.py
```

## 3. 잠재 공간 분포 확인
- 각 모델 별로 0부터 9까지 각 숫자의 평균 잠재 공간 좌표 label_mean을 확인 가능
```
python test.py
```

## 4. 웹 기반 이미지 생성 확인
- 웹 기반 테스트 서버를 구동
```
python gradio_test.py
```
- 로컬 주소인 http://127.0.0.1:7860로 브라우저를 통해 접속
- 웹 화면에서 Number 칸에 원하는 숫자를 입력
- z0과 z1 슬라이더를 조절하여 이미지 생성 결과를 확인
