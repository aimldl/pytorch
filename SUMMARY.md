# SUMMARY.md

이 프로젝트(`pytorch-llm-systems`)는 PyTorch 코어부터 거대 언어 모델(LLM) 구축, 학습 에코시스템, 스케일링, 서빙, MoE(Mixture of Experts) 아키텍처에 이르기까지, 단계별로 실습하고 학습할 수 있도록 설계된 체계적인 커리큘럼 구조를 가지고 있습니다.

자세한 구조는 [DIRECTORY_STRUCTURE.md](file:///Users/aimldl/my/forge/pytorch-llm-systems/DIRECTORY_STRUCTURE.md)에 명세되어 있으며, 주요 구성은 다음과 같습니다.

---

## 1. 루트 폴더의 핵심 가이드 및 설정 파일
* **[README.md](file:///Users/aimldl/my/forge/pytorch-llm-systems/README.md)**: 레포지토리의 기본 소개와 PyTorch 라이브러리에 대한 개요가 담겨 있습니다.
* **[DIRECTORY_STRUCTURE.md](file:///Users/aimldl/my/forge/pytorch-llm-systems/DIRECTORY_STRUCTURE.md)**: 전체 커리큘럼의 단계별 디렉토리 및 실습 내용에 대한 상세 명세서입니다.
* **[PREFACE.md](file:///Users/aimldl/my/forge/pytorch-llm-systems/PREFACE.md)**: 프로젝트의 철학과 트랙별 전후 관계를 설명합니다.
* **[SETUP.md](file:///Users/aimldl/my/forge/pytorch-llm-systems/SETUP.md)**: 개발 환경(CUDA, Python 가상환경 등) 인프라 구축 가이드입니다.
* **[env/](file:///Users/aimldl/my/forge/pytorch-llm-systems/env)**: 프로젝트 가상환경 정의 및 패키지 의존성을 관리하는 디렉토리입니다.
* **[pipeline.py](file:///Users/aimldl/my/forge/pytorch-llm-systems/pipeline.py) / [generate_curriculum.py](file:///Users/aimldl/my/forge/pytorch-llm-systems/generate_curriculum.py)**: 커리큘럼 관리와 파이프라인 처리를 돕는 유틸리티 스크립트입니다.

---

## 2. 단계별 커리큘럼 폴더 구조 (`1-pytorch-core` ~ `7-projects`)

각 폴더는 학습 난이도와 주제에 따라 독립된 세부 실습 디렉토리(01~09)로 세분화되어 있습니다.

### 📂 [1-pytorch-core/](file:///Users/aimldl/my/forge/pytorch-llm-systems/1-pytorch-core) (파이토치 코어 엔진 마스터)
* 텐서(Tensor)의 조작과 Autograd 역전파 원리부터 시작하여, `nn.Module` 구현, 커스텀 데이터셋 로딩, 분산 학습(DDP) 기초, `torch.compile` 같은 최신 성능 최적화 기법을 학습합니다.

### 📂 [2-llm/](file:///Users/aimldl/my/forge/pytorch-llm-systems/2-llm) (Core LLM Capabilities)
* 트랜스포머(Transformer)의 수학적 기초(MHA, RoPE)를 바닥부터 구현하고, 소형 GPT 생성 모델 구축, LoRA/QLoRA 효율적 파인튜닝, SFT, 그리고 인간 선호도 정렬(PPO, DPO)에 이르기까지 핵심 LLM 방법론을 직접 실습합니다.

### 📂 [3-ecosystem/](file:///Users/aimldl/my/forge/pytorch-llm-systems/3-ecosystem) (필수 오픈소스 에코시스템)
* Hugging Face(Transformers, PEFT, TRL), PyTorch Lightning, DeepSpeed(ZeRO 1/2/3), Megatron-LM, NVIDIA NeMo 등 AI 연구 및 제품 개발 시 필수적인 프레임워크들의 코어 소스코드 분석과 활용을 다룹니다.

### 📂 [4-scaling/](file:///Users/aimldl/my/forge/pytorch-llm-systems/4-scaling) (DataOps & Training MLOps)
* 대용량 텍스트 스트리밍을 위한 Ray Data, 분산 학습 프레임워크(FSDP), 다중 노드 GPU 통신, Slurm 클러스터 오케스트레이션 및 결함 허용(TorchElastic), CI/CD 파이프라인을 통한 자동화를 학습합니다.

### 📂 [5-serving/](file:///Users/aimldl/my/forge/pytorch-llm-systems/5-serving) (Inference LLMOps 배포 인프라)
* 로컬 추론(Ollama), 비동기 API 서빙(FastAPI), 고성능 엔진(vLLM, Triton), 모델 경량화(GGUF, AWQ, GPTQ) 및 모니터링 시스템(Prometheus, Grafana, LangFuse)을 연동하여 프로덕션급 추론 인프라를 구축합니다.

### 📂 [6-moe/](file:///Users/aimldl/my/forge/pytorch-llm-systems/6-moe) (Mixture of Experts 특화 아키텍처)
* 희소(Sparse) 모델의 동작 원리인 conditional computation, 다양한 gating/routing(Top-k, Softmax) 구현, expert collapse 방지 로스 설계, EP(전문가 병렬화) 통신, 그리고 최신 DeepSeek-V3 스타일의 아키텍처와 추론 병목 해결법을 다룹니다.

### 📂 [7-projects/](file:///Users/aimldl/my/forge/pytorch-llm-systems/7-projects) (완벽한 Project Ladder 포트폴리오)
* 1단계부터 6단계까지 학습한 내용을 점진적으로 통합하여 빌드하는 포트폴리오 프로젝트 모음입니다.
  * 기초 회귀 분석부터 CNN 이미지 분류기, 바닥부터 만드는 Transformer, Mini-GPT 생성기, 커스텀 SFT/LoRA 챗봇, 그리고 분산 프리트레이닝을 거쳐 최종적으로는 **엔드투엔드 밀집형(Dense) LLM 시스템** 및 **DeepSeek 스타일의 엔드투엔드 MoE LLM 시스템**을 구축하게 됩니다.
