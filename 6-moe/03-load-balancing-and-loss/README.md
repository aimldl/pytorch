# Expert Load Balancing & Loss Formulation

이 디렉토리는 **엑스퍼트 편중(Expert Collapse) 방지를 위한 Auxiliary Loss 및 Router Z-loss 설계**에 대한 학습 및 실습을 위한 단계를 다룹니다.

## 📖 학습 내용 요약
# Expert Load Balancing & Loss Formulation

## Auxiliary Loss & Router Z-Loss
특정 전문가에게만 연산이 쏠리고 다른 전문가들은 학습되지 못하는 **Expert Collapse** 현상을 막기 위해, 각 전문가에게 균등하게 연산이 배분되도록 보조 손실(Auxiliary Loss) 함수를 추가합니다.
수식:
$$L_{aux} = N \sum_{i=1}^N f_i \cdot P_i$$
* $N$: 전문가 개수
* $f_i$: 해당 배치에서 전문가 $i$가 선택된 토큰의 비율
* $P_i$: 전문가 $i$로 라우팅된 평균 게이팅 값


## 🛠️ 실습 노트북 실행하기
학습을 위해 같은 디렉토리 내에 생성된 [lesson.ipynb](lesson.ipynb) 주피터 노트북을 실행하여 실습을 진행하십시오.

* **환경 검증**: PyTorch 및 CUDA 동작 확인
* **이론 기반 코드 실습**: 핵심 함수 및 모델 구조 탑재
* **자가 검증 챌린지**: 스스로 코드를 완성해 보며 이해도를 증진
* **정답 가이드 코드 포함**: 정답 가이드 코드를 통한 빠른 피드백 제공
