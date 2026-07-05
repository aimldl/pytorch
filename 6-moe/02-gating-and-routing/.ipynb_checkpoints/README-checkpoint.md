# MoE Gating and Routing Mechanism

이 디렉토리는 **Top-k Routing, Softmax Gating 수식 코드 구현 및 Capacity Factor 병목 분석**에 대한 학습 및 실습을 위한 단계를 다룹니다.

## 📖 학습 내용 요약
# MoE Gating and Routing Mechanism

## Top-K Routing & Softmax Gating
Mixture of Experts(MoE) 구조에서는 각 토큰 $x$에 대해 이를 처리하기에 적합한 상위 $k$개의 Expert를 할당하는 라우터(Router) 연산이 핵심입니다.
$$G(x) = \text{Softmax}(\text{KeepTopK}(H(x), k))$$
여기서 $H(x) = W_g x$는 토큰에 대한 각 전문가별 게이팅 로짓 점수입니다. KeepTopK는 상위 $k$개 항목을 제외한 나머지를 $-\infty$로 치워 정규화된 게이트 가중치를 얻습니다.


## 🛠️ 실습 노트북 실행하기
학습을 위해 같은 디렉토리 내에 생성된 [lesson.ipynb](lesson.ipynb) 주피터 노트북을 실행하여 실습을 진행하십시오.

* **환경 검증**: PyTorch 및 CUDA 동작 확인
* **이론 기반 코드 실습**: 핵심 함수 및 모델 구조 탑재
* **자가 검증 챌린지**: 스스로 코드를 완성해 보며 이해도를 증진
* **정답 가이드 코드 포함**: 정답 가이드 코드를 통한 빠른 피드백 제공
