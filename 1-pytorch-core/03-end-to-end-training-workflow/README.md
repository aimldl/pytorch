# End-to-End Training Workflow

이 디렉토리는 **Dataset, DataLoader 기반 데이터 파이프라인 및 표준 학습 루프 격리**에 대한 학습 및 실습을 위한 단계를 다룹니다.

## 📖 학습 내용 요약
# 3. End-to-End Training Workflow

## 3.1 Dataset & DataLoader
학습 데이터를 효과적으로 로드하고 미니배치(Mini-batch) 형태로 처리하기 위해 `Dataset`과 `DataLoader`를 사용합니다.
* `Dataset`: 전체 데이터셋 크기를 나타내는 `__len__()`과 특정 인덱스의 샘플을 반환하는 `__getitem__()`을 구현하는 추상 클래스입니다.
* `DataLoader`: 데이터셋을 래핑하여 멀티프로세싱(num_workers), 셔플링(shuffle), 일괄 처리(batch_size)를 관리합니다.

## 3.2 Optimization & Loss
모델 파라미터는 그라디언트를 기반으로 `optim` 패키지의 옵티마이저(SGD, Adam 등)를 통해 업데이트됩니다. 매 스텝마다 `optimizer.zero_grad()`를 통해 이전 그라디언트를 명시적으로 지우고 시작해야 합니다.


## 🛠️ 실습 노트북 실행하기
학습을 위해 같은 디렉토리 내에 생성된 [lesson.ipynb](lesson.ipynb) 주피터 노트북을 실행하여 실습을 진행하십시오.

* **환경 검증**: PyTorch 및 CUDA 동작 확인
* **이론 기반 코드 실습**: 핵심 함수 및 모델 구조 탑재
* **자가 검증 챌린지**: 스스로 코드를 완성해 보며 이해도를 증진
* **정답 가이드 코드 포함**: 정답 가이드 코드를 통한 빠른 피드백 제공
