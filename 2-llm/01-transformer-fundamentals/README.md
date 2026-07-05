# Transformer Fundamentals

이 디렉토리는 **멀티 헤드 어텐션, RoPE(회전 위치 임베딩) 수식 코드 구현 및 블록 빌드**에 대한 학습 및 실습을 위한 단계를 다룹니다.

## 📖 학습 내용 요약
# Transformer Fundamentals

## Multi-Head Attention (MHA) & RoPE (Rotary Position Embedding)
Transformer의 핵심 구성 요소인 Multi-Head Attention(MHA)과 현대 LLM에서 필수적으로 사용되는 RoPE(Rotary Position Embedding)의 동작 원리를 다룹니다.

### Multi-Head Attention 수식:
$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$$

### RoPE (Rotary Position Embedding):
기존의 Absolute/Relative Position Embedding과 달리 복소수 공간에서의 회전 변환을 통해 상대적인 위치 정보를 Query와 Key에 주입합니다.


## 🛠️ 실습 노트북 실행하기
학습을 위해 같은 디렉토리 내에 생성된 [lesson.ipynb](lesson.ipynb) 주피터 노트북을 실행하여 실습을 진행하십시오.

* **환경 검증**: PyTorch 및 CUDA 동작 확인
* **이론 기반 코드 실습**: 핵심 함수 및 모델 구조 탑재
* **자가 검증 챌린지**: 스스로 코드를 완성해 보며 이해도를 증진
* **정답 가이드 코드 포함**: 정답 가이드 코드를 통한 빠른 피드백 제공
