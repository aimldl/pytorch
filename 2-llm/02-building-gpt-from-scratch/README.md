# Building GPT From Scratch

이 디렉토리는 **인과적 마스킹(Causal Masking)이 적용된 바닥부터 텍스트 생성까지 가능한 토이 GPT 완공**에 대한 학습 및 실습을 위한 단계를 다룹니다.

## 📖 학습 내용 요약
# Building GPT From Scratch

## Causal Masking & Decoding
GPT는 Autoregressive(자기회귀) 모델로서 이전 토큰들만 참조할 수 있도록 인과적 마스킹(Causal Masking)을 처리해야 합니다.


## 🛠️ 실습 노트북 실행하기
학습을 위해 같은 디렉토리 내에 생성된 [lesson.ipynb](lesson.ipynb) 주피터 노트북을 실행하여 실습을 진행하십시오.

* **환경 검증**: PyTorch 및 CUDA 동작 확인
* **이론 기반 코드 실습**: 핵심 함수 및 모델 구조 탑재
* **자가 검증 챌린지**: 스스로 코드를 완성해 보며 이해도를 증진
* **정답 가이드 코드 포함**: 정답 가이드 코드를 통한 빠른 피드백 제공
