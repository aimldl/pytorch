# DIRECTORY_STRUCTURE.md

## 1. 레포지토리 트리 구조 (Clean Tree Layout)

```text
pytorch-llm-systems/
├── DIRECTORY_STRUCTURE.md
├── flow_safe_prompt.md
├── README.md
├── PREFACE.md
├── SETUP.md
├── env/
├── 1-pytorch-core/
│   ├── 01-getting-started-with-tensors-and-autograd
│   ├── 02-building-your-first-neural-network
│   ├── 03-end-to-end-training-workflow
│   ├── 04-improving-training-and-debugging-models
│   ├── 05-learning-common-model-architectures
│   ├── 06-working-with-real-world-datasets-and-tasks
│   ├── 07-modern-pytorch-features-and-performance
│   ├── 08-scaling-to-distributed-and-production
│   └── 09-advanced-research-and-customization
├── 2-llm/
│   ├── 01-transformer-fundamentals
│   ├── 02-building-gpt-from-scratch
│   ├── 03-full-and-efficient-finetuning
│   ├── 04-instruction-tuning-and-sft
│   ├── 05-rlhf-and-alignment
│   ├── 06-llm-dataset-and-tokenization
│   ├── 07-pretraining-small-language-model
│   ├── 08-scaling-training-with-megatron-and-nemo
│   └── 09-evaluation-and-benchmarking
├── 3-ecosystem/
│   ├── 01-huggingface-core
│   ├── 02-pytorch-lightning
│   ├── 03-huggingface-peft-trl
│   ├── 04-quantization-tools
│   ├── 05-deepspeed
│   ├── 06-megatron-lm
│   ├── 07-nvidia-nemo
│   ├── 08-google-maxtext
│   └── 09-framework-interoperability
├── 4-scaling/
│   ├── 01-data-pipeline
│   ├── 02-experiment-management
│   ├── 03-memory-optimization
│   ├── 04-distributed-training
│   ├── 05-multi-node-gpu
│   ├── 06-slurm-cluster
│   ├── 07-fault-tolerance
│   ├── 08-ml-cicd-pipelines
│   └── 09-model-registry
├── 5-serving/
│   ├── 01-ollama
│   ├── 02-fastapi
│   ├── 03-vllm
│   ├── 04-model-quantization
│   ├── 05-serving-optimization
│   ├── 06-triton-inference-server
│   ├── 07-torchserve
│   ├── 08-llm-gateway-and-router
│   └── 09-serving-observability
├── 6-moe/
│   ├── 01-moe-fundamentals
│   ├── 02-gating-and-routing
│   ├── 03-load-balancing-and-loss
│   ├── 04-building-moe-from-scratch
│   ├── 05-expert-parallelism
│   ├── 06-advanced-moe-architectures
│   ├── 07-moe-pretraining-pipelines
│   ├── 08-moe-inference-and-serving
│   └── 09-moe-evaluation-and-analysis
└── 7-projects/
    ├── 01-tensor-and-regression
    ├── 02-simple-mlp
    ├── 03-cnn-classification
    ├── 04-transformer-from-scratch
    ├── 05-mini-gpt
    ├── 06-custom-sft-and-lora-alignment
    ├── 07-distributed-pretraining-system
    ├── 08-end-to-end-dense-llm-system
    └── 09-end-to-end-moe-llm-system
```



## 2. 단계별 상세 각주 및 커리큘럼 명세 (Curriculum Details)

### 루트 파일 및 공통 가이드

| **파일/디렉토리명** | **설명**                                                     |
| ------------------- | ------------------------------------------------------------ |
| `README.md`         | 레포지토리 전체 소개 및 통합 퀵스타트 가이드                 |
| `PREFACE.md`        | 레포지토리 철학, Flow State 설계 원리 및 트랙 간 전후 인과관계 명세 |
| `SETUP.md`          | 통합 인프라 및 CUDA, 가상환경 구축 가이드                    |
| `env/`              | 가상환경 정의, pip/conda requirements.txt 및 패키지 락 파일 관리 |

### 1-pytorch-core (1단계: 파이토치 코어 엔진 마스터)

| **세부 디렉토리**                               | **학습 목표 및 실습 내용**                                   |
| ----------------------------------------------- | ------------------------------------------------------------ |
| `01-getting-started-with-tensors-and-autograd`  | 텐서의 차원 조작 및 역전파(Autograd)의 수학적 구현 원리      |
| `02-building-your-first-neural-network`         | nn.Module, Functional API를 활용한 순정 신경망 아키텍처 빌드 |
| `03-end-to-end-training-workflow`               | Dataset, DataLoader 기반 데이터 파이프라인 및 표준 학습 루프 격리 |
| `04-improving-training-and-debugging-models`    | 가중치 초기화, 정규화(Batch/Layer Norm), 학습 디버깅 및 완벽 제어 |
| `05-learning-common-model-architectures`        | CNN, RNN부터 현대 LLM의 뼈대가 되는 기초 Vision Transformer 구조 구현 |
| `06-working-with-real-world-datasets-and-tasks` | 이미지/텍스트 멀티모달 커스텀 전처리 및 다중 태스크 손실 함수 설계 |
| `07-modern-pytorch-features-and-performance`    | torch.compile(정적 그래프 컴파일), AMP(혼합 정밀도), 프로파일러 최적화 |
| `08-scaling-to-distributed-and-production`      | 단일 노드 다중 GPU 통신 기초(DDP) 및 TorchScript를 통한 모델 직렬화 |
| `09-advanced-research-and-customization`        | 커스텀 Autograd Function 구현 및 연구용 고급 확장 기능 개발  |

### 2-llm (2단계: Core LLM Capabilities)

| **세부 디렉토리**                            | **학습 목표 및 실습 내용**                                   |
| -------------------------------------------- | ------------------------------------------------------------ |
| `01-transformer-fundamentals`                | 멀티 헤드 어텐션, RoPE(회전 위치 임베딩) 수식 코드 구현 및 블록 빌드 |
| `02-building-gpt-from-scratch`               | 인과적 마스킹(Causal Masking)이 적용된 바닥부터 텍스트 생성까지 가능한 토이 GPT 완공 |
| `03-full-and-efficient-finetuning`           | PEFT 패러다임 마스터 (LoRA 가중치 어댑터 수식 구현, QLoRA 4비트 양자화) |
| `04-instruction-tuning-and-sft`              | Alpaca/ShareGPT 스타일 지시문 데이터 가공 및 SFT 학습 엔진 구축 |
| `05-rlhf-and-alignment`                      | 인간 선호도 정렬 기법 (PPO 정책 최적화 및 최신 트렌드인 DPO 직접 구현) |
| `06-llm-dataset-and-tokenization`            | 대규모 프리트레이닝을 위한 BPE 토크나이저 훈련 및 수십억 토큰 데이터 정제 필터링 |
| `07-pretraining-small-language-model`        | 단일 GPU 환경 소형 base 모델(약 100M~500M) 프리트레이닝 파이프라인 완공 |
| `08-scaling-training-with-megatron-and-nemo` | 3D Parallelism 진입을 위한 텐서/파이프라인 병렬화 수학적 기초 |
| `09-evaluation-and-benchmarking`             | MMLU, GSM8K, HumanEval 등 오픈소스 LLM 벤치마크 평가 메커니즘 파이프라인 |

### 3-ecosystem (3단계: 필수 오픈소스 에코시스템)

| **세부 디렉토리**               | **학습 목표 및 실습 내용**                                   |
| ------------------------------- | ------------------------------------------------------------ |
| `01-huggingface-core`           | Transformers, Datasets, Hub API와 내부 소스 코드 레벨 분석 및 활용 |
| `02-pytorch-lightning`          | 연구/개발용 보일러플레이트 코드를 완전 제거한 엔지니어링 코드의 표준화 |
| `03-huggingface-peft-trl`       | HF PEFT 및 TRL 라이브러리 결합을 통한 초고속 파인튜닝/정렬 실무 실습 |
| `04-quantization-tools`         | bitsandbytes(4/8비트), AutoGPTQ/AWQ를 활용한 로컬 메모리 극한 절약 기술 |
| `05-deepspeed`                  | 가중치, 그라디언트, 옵티마이저 분할을 통한 Zero Redundancy Optimizer(ZeRO 1,2,3) 정복 |
| `06-megatron-lm`                | NVIDIA 초거대 분산 학습 엔진의 분산 텐서 연산 코어 메커니즘 분석 |
| `07-nvidia-nemo`                | 엔터프라이즈 레벨 거함 프레임워크 기반 YAML 설정 제어 및 가속화 파이프라인 |
| `08-google-maxtext`             | XLA 기반 Cloud TPU 인프라 환경 최적화 대규모 학습 프레임워크 맛보기 |
| `09-framework-interoperability` | Safetensors 포맷 변환, 체크포인트 상호 호환 및 가중치 매핑 기술 |

### 4-scaling (4단계: DataOps & Training MLOps)

| **세부 디렉토리**          | **학습 목표 및 실습 내용**                                   |
| -------------------------- | ------------------------------------------------------------ |
| `01-data-pipeline`         | Ray Data 기반 대용량 텍스트 멀티 노드 스트리밍 및 데이터 버저닝 (DataOps) |
| `02-experiment-management` | WandB, MLflow를 활용한 하이퍼파라미터 튜닝(HPO) 및 대규모 실험 실시간 트래킹 |
| `03-memory-optimization`   | FP8/BF16 학습, FlashAttention-3, Gradient Checkpointing 적용 및 메모리 분석 |
| `04-distributed-training`  | 단일 노드 멀티 GPU 분산 학습 백엔드 (DDP vs FSDP 코어 실무 메커니즘) |
| `05-multi-node-gpu`        | 멀티 노드 클러스터 스케일업 확장 및 InfiniBand, NCCL 통신 토폴로지 프로파일링 |
| `06-slurm-cluster`         | HPC 클러스터 오케스트레이션 및 sbatch, srun 기반 대규모 Job 스케줄링 운영 |
| `07-fault-tolerance`       | TorchElastic 기반 분산 체크포인팅 및 GPU 노드 데드 시 자동 회복 탄력성 인프라 |
| `08-ml-cicd-pipelines`     | GitHub Actions/Kubeflow 기반 학습 파이프라인 자동화 및 모델 성능 리그레션 방어 |
| `09-model-registry`        | 프로덕션 배포 가능한 최적 체크포인트 검증 및 메타데이터 자동 버전 관리 |

### 5-serving (5단계: Inference LLMOps 배포 인프라)

| **세부 디렉토리**            | **학습 목표 및 실습 내용**                                   |
| ---------------------------- | ------------------------------------------------------------ |
| `01-ollama`                  | 초고속 로컬 LLM 구동 엔진 가동 및 로컬 가벼운 추론 파이프라인 실무 |
| `02-fastapi`                 | Async/Await 및 SSE(Server-Sent Events) 기반 초고속 텍스트 스트리밍 웹 API 설계 |
| `03-vllm`                    | 프로덕션 필수 엔진 구축 및 VRAM 파편화를 제거하는 PagedAttention 코어 마스터 |
| `04-model-quantization`      | GGUF, AWQ, GPTQ 등 배포 환경 스펙에 맞춘 모델 경량화 및 직렬화 포맷 변환 |
| `05-serving-optimization`    | Continuous Batching, Speculative Decoding 가속 기술 수식 및 엔진 구현 |
| `06-triton-inference-server` | 엔터프라이즈 멀티 모델 서빙 아키텍처 및 TensorRT-LLM 엔진 연동 가속 |
| `07-torchserve`              | PyTorch 네이티브(Vision/NLP) 비즈니스 모델 서빙 표준화 핸들러 및 파이프라인 |
| `08-llm-gateway-and-router`  | LiteLLM 기반 멀티 엔드포인트 라우팅, 부하분산(Load Balancing), 비용 트래킹 Gateway |
| `09-serving-observability`   | Prometheus, Grafana, LangFuse 통합 기반 추론 메트릭 모니터링 및 트레이싱 |

### 6-moe (6단계: Mixture of Experts 특화 아키텍처)

| **세부 디렉토리**                | **학습 목표 및 실습 내용**                                   |
| -------------------------------- | ------------------------------------------------------------ |
| `01-moe-fundamentals`            | 조건부 연산(Conditional Computation), 밀집(Dense) 대비 희소(Sparse) 모델의 경제성 |
| `02-gating-and-routing`          | Top-k Routing, Softmax Gating 수식 코드 구현 및 Capacity Factor 병목 분석 |
| `03-load-balancing-and-loss`     | 엑스퍼트 편중(Expert Collapse) 방지를 위한 Auxiliary Loss 및 Router Z-loss 설계 |
| `04-building-moe-from-scratch`   | 바닥부터 순정 PyTorch 코드로 설계하는 완벽한 Sparse MoE 레이어 구현 |
| `05-expert-parallelism`          | 전문가 병렬화(EP) 통신 메커니즘 분석 및 DeepSpeed/Megatron MoE 연동 분산 학습 |
| `06-advanced-moe-architectures`  | Shared Experts 및 Fine-Grained Experts 구조 분석 (DeepSeek-V3 스타일) |
| `07-moe-pretraining-pipelines`   | MoE 전용 수십 대 GPU 분산 프리트레이닝 가동 및 학습 불안정성(Exploding Loss) 제어 |
| `08-moe-inference-and-serving`   | MoE 추론 특유의 VRAM 스와핑 병목 해결, vLLM MoE 가속화 및 엑스퍼트 캐싱 최적화 |
| `09-moe-evaluation-and-analysis` | 입력 텍스트 도메인별 전문가 활성화 패턴(Activation Pattern) 시각화 및 라우팅 분석 |

### 7-projects (7단계: 완벽한 Project Ladder 포트폴리오)

| **세부 디렉토리**                   | **연계 트랙 및 최종 빌드 타겟 프로젝트 내용**                |
| ----------------------------------- | ------------------------------------------------------------ |
| `01-tensor-and-regression`          | `[1-pytorch-core 매칭]` 기초 연산 및 선형/로지스틱 회귀 학습 파이프라인 직접 구현 |
| `02-simple-mlp`                     | `[1-pytorch-core 매칭]` 완전 연결 신경망(MLP) 기반 커스텀 데이터 분류기 제작 |
| `03-cnn-classification`             | `[1-pytorch-core 매칭]` 컴퓨터 비전 백본 아키텍처 빌드 및 이미지 인식 모델 완성 |
| `04-transformer-from-scratch`       | `[2-llm 매칭]` 오직 수식 논문만 보고 매뉴얼로 짜는 오리지널 트랜스포머 인코더/디코더 |
| `05-mini-gpt`                       | `[2-llm 매칭]` 자율적으로 실시간 문장을 생성해내는 가벼운 생성 언어 모델(Mini-GPT) 완성 |
| `06-custom-sft-and-lora-alignment`  | `[2/3단계 매칭]` 오픈소스 Llama/Gemma를 가져와 나만의 전용 도메인 챗봇으로 SFT/LoRA 정렬 |
| `07-distributed-pretraining-system` | `[4단계 매칭]` Slurm 클러스터 환경에서 FSDP를 이용하여 소형 대규모 프리트레이닝 구동 |
| `08-end-to-end-dense-llm-system`    | `[5단계 매칭]` 표준 밀집형(Dense) 모델 기반의 ML/LLMOps 인프라, 서빙, 모니터링 자동화 통합 시스템 |
| `09-end-to-end-moe-llm-system`      | `[6단계 매칭]` 최신 DeepSeek 아키텍처 스타일의 초거대 분산 MoE 모델을 포함하는 최상위 인프라 통합 구축 |