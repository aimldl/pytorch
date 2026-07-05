# Parameter Efficient Finetuning (LoRA)

이 디렉토리는 **PEFT 패러다임 마스터 (LoRA 가중치 어댑터 수식 구현, QLoRA 4비트 양자화)**에 대한 학습 및 실습을 위한 단계를 다룹니다.

## 📖 학습 내용 요약
# Parameter Efficient Finetuning (LoRA)

## Low-Rank Adaptation (LoRA)의 수학적 원리
기존 가중치 $W_0 \in \mathbb{R}^{d \times k}$를 고정(Freeze)하고, 랭크 $r \ll \min(d, k)$를 갖는 두 저차원 행렬 $A \in \mathbb{R}^{r \times k}$와 $B \in \mathbb{R}^{d \times r}$를 추가하여 학습 가중치 파라미터를 극적으로 줄입니다.
$$h = W_0 x + \Delta W x = W_0 x + \frac{\alpha}{r} (B A) x$$


## 🛠️ 실습 노트북 실행하기
학습을 위해 같은 디렉토리 내에 생성된 [lesson.ipynb](lesson.ipynb) 주피터 노트북을 실행하여 실습을 진행하십시오.

* **환경 검증**: PyTorch 및 CUDA 동작 확인
* **이론 기반 코드 실습**: 핵심 함수 및 모델 구조 탑재
* **자가 검증 챌린지**: 스스로 코드를 완성해 보며 이해도를 증진
* **정답 가이드 코드 포함**: 정답 가이드 코드를 통한 빠른 피드백 제공
