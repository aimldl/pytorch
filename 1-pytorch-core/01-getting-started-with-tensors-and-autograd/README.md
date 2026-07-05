# Tensors and Autograd Fundamentals

이 디렉토리는 **텐서의 차원 조작 및 역전파(Autograd)의 수학적 구현 원리**에 대한 학습 및 실습을 위한 단계를 다룹니다.

## 📖 학습 내용 요약
# 1. Tensors & Autograd Fundamentals

## 1.1 Tensor Operations & Dimensions
PyTorch의 핵심 자료구조는 다차원 행렬인 **Tensor**입니다. NumPy의 ndarray와 유사하지만 GPU 연산 가속을 지원합니다.
* `view()`와 `reshape()`: 차원을 재조정합니다. `view()`는 원래 텐서의 데이터 버퍼를 공유하는 뷰를 생성(메모리 인접성 필요)하고, `reshape()`는 필요시 데이터를 복사합니다.
* `transpose()`와 `permute()`: 차원의 축을 변경합니다.

## 1.2 Autograd (자동 미분) 원리
PyTorch는 Dynamic Computation Graph (동적 연산 그래프)를 기반으로 자동 미분(**Autograd**)을 실행합니다.
* `requires_grad=True`로 설정된 텐서의 연산은 DAG(Directed Acyclic Graph)로 기록됩니다.
* `.backward()`가 호출되면 연산 그래프의 역순으로 Chain Rule(연쇄 법칙)을 적용해 그라디언트를 계산하여 `.grad` 속성에 누적시킵니다.


## 🛠️ 실습 노트북 실행하기
학습을 위해 같은 디렉토리 내에 생성된 [lesson.ipynb](lesson.ipynb) 주피터 노트북을 실행하여 실습을 진행하십시오.

* **환경 검증**: PyTorch 및 CUDA 동작 확인
* **이론 기반 코드 실습**: 핵심 함수 및 모델 구조 탑재
* **자가 검증 챌린지**: 스스로 코드를 완성해 보며 이해도를 증진
* **정답 가이드 코드 포함**: 정답 가이드 코드를 통한 빠른 피드백 제공
