# Building Your First Neural Network

이 디렉토리는 **nn.Module, Functional API를 활용한 순정 신경망 아키텍처 빌드**에 대한 학습 및 실습을 위한 단계를 다룹니다.

## 📖 학습 내용 요약
# 2. Building Your First Neural Network

## 2.1 nn.Module & nn.Parameter
PyTorch에서 신경망을 정의할 때의 기본 클래스는 `nn.Module`입니다.
* `__init__`에서 네트워크 계층(Layer)과 학습 가능한 파라미터(`nn.Parameter` 또는 하위 `nn.Module` 객체들)를 선언합니다.
* `forward`에서 입력 텐서가 각 계층을 통과하여 출력이 만들어지는 연산 흐름을 정의합니다.
* `nn.Linear`는 선형 변환 $y = xW^T + b$를 구현한 미리 정의된 모듈입니다.


## 🛠️ 실습 노트북 실행하기
학습을 위해 같은 디렉토리 내에 생성된 [lesson.ipynb](lesson.ipynb) 주피터 노트북을 실행하여 실습을 진행하십시오.

* **환경 검증**: PyTorch 및 CUDA 동작 확인
* **이론 기반 코드 실습**: 핵심 함수 및 모델 구조 탑재
* **자가 검증 챌린지**: 스스로 코드를 완성해 보며 이해도를 증진
* **정답 가이드 코드 포함**: 정답 가이드 코드를 통한 빠른 피드백 제공
