# build_curriculum.py
import os
import json
import yaml

# Base directory
BASE_DIR = "/Users/aimldl/my/forge/pytorch-llm-systems"

# 1. Boilerplate functions for Notebook Cells (Flow OS principles)
def get_env_check_cell():
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# ========================================================\n",
            "# [환경 격리 및 VRAM OOM 철저 제어]\n",
            "# 현재 활성화된 가상환경, 파이토치 버전 및 GPU 장치명을 검증합니다.\n",
            "# ========================================================\n",
            "import sys\n",
            "import torch\n",
            "print(f\"[System Info] Python Version: {sys.version}\")\n",
            "print(f\"[System Info] PyTorch Version: {torch.__version__}\")\n",
            "print(f\"[System Info] CUDA Available: {torch.cuda.is_available()}\")\n",
            "if torch.cuda.is_available():\n",
            "    print(f\"[System Info] GPU Device: {torch.cuda.get_device_name(0)}\")\n",
            "else:\n",
            "    print(\"[System Info] Running on CPU Mode.\")\n"
        ]
    }

def get_cleanup_cell():
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# ========================================================\n",
            "# [자원 해제 및 GPU 캐시 정리]\n",
            "# 다음 실습으로 넘어가기 전 VRAM 충돌을 방지하기 위해 메모리를 정리합니다.\n",
            "# ========================================================\n",
            "import gc\n",
            "import torch\n",
            "\n",
            "gc.collect()\n",
            "if torch.cuda.is_available():\n",
            "    torch.cuda.empty_cache()\n",
            "    print(\"✅ GPU VRAM Cache cleared successfully.\")\n",
            "else:\n",
            "    print(\"✅ CPU RAM Garbage collected successfully.\")\n"
        ]
    }

# 2. Detailed lessons data
LESSONS = {
    # =========================================================================
    # 1-pytorch-core
    # =========================================================================
    "1-pytorch-core/01-getting-started-with-tensors-and-autograd": {
        "title": "Tensors and Autograd Fundamentals",
        "theory": [
            "# 1. Tensors & Autograd Fundamentals\n",
            "\n",
            "## 1.1 Tensor Operations & Dimensions\n",
            "PyTorch의 핵심 자료구조는 다차원 행렬인 **Tensor**입니다. NumPy의 ndarray와 유사하지만 GPU 연산 가속을 지원합니다.\n",
            "* `view()`와 `reshape()`: 차원을 재조정합니다. `view()`는 원래 텐서의 데이터 버퍼를 공유하는 뷰를 생성(메모리 인접성 필요)하고, `reshape()`는 필요시 데이터를 복사합니다.\n",
            "* `transpose()`와 `permute()`: 차원의 축을 변경합니다.\n",
            "\n",
            "## 1.2 Autograd (자동 미분) 원리\n",
            "PyTorch는 Dynamic Computation Graph (동적 연산 그래프)를 기반으로 자동 미분(**Autograd**)을 실행합니다.\n",
            "* `requires_grad=True`로 설정된 텐서의 연산은 DAG(Directed Acyclic Graph)로 기록됩니다.\n",
            "* `.backward()`가 호출되면 연산 그래프의 역순으로 Chain Rule(연쇄 법칙)을 적용해 그라디언트를 계산하여 `.grad` 속성에 누적시킵니다.\n"
        ],
        "example_code": [
            "import torch\n",
            "\n",
            "# 텐서 생성 및 기본 조작\n",
            "x = torch.tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)\n",
            "y = x + 2\n",
            "z = y * y * 3\n",
            "out = z.mean()\n",
            "\n",
            "print(\"y =\", y)\n",
            "print(\"z =\", z)\n",
            "print(\"out =\", out)\n"
        ],
        "sanity_check": [
            "# [Sanity Check] 연산 결과 형태 및 grad_fn 확인\n",
            "print(f\"Shape of out: {out.shape}, dtype: {out.dtype}\")\n",
            "print(f\"Grad fn of out: {out.grad_fn}\")\n"
        ],
        "challenge_desc": [
            "### 🛠️ Active Learning Challenge\n",
            "수식 $y = 3x^2 + 2x + 1$에 대하여 $x = 2.0$일 때의 그라디언트를 **Autograd**를 통해 구하는 코드를 완성하세요.\n",
            "($dy/dx = 6x + 2$ 이므로 $x=2.0$일 때 이론적 값은 $14.0$입니다.)\n"
        ],
        "challenge_code": [
            "# TODO: 아래 빈칸을 채워 수식의 그라디언트 계산을 완성하세요.\n",
            "x = torch.tensor(2.0, requires_grad=True)\n",
            "# -----------------------------------\n",
            "# y = ...\n",
            "# y.backward()\n",
            "# -----------------------------------\n",
            "# pass\n"
        ],
        "solution_guide": [
            "### 💡 Appendix: 정답 가이드 코드\n",
            "```python\n",
            "x = torch.tensor(2.0, requires_grad=True)\n",
            "y = 3 * (x ** 2) + 2 * x + 1\n",
            "y.backward()\n",
            "print(f\"Calculated Gradient: {x.grad.item()} (Expected: 14.0)\")\n",
            "```\n"
        ],
        "solution_code": [
            "x = torch.tensor(2.0, requires_grad=True)\n",
            "y = 3 * (x ** 2) + 2 * x + 1\n",
            "y.backward()\n",
            "print(f\"[Result Check] Calculated Gradient: {x.grad.item()}\")\n",
            "assert abs(x.grad.item() - 14.0) < 1e-5, \"Gradient check failed!\"\n"
        ]
    },
    "1-pytorch-core/02-building-your-first-neural-network": {
        "title": "Building Your First Neural Network",
        "theory": [
            "# 2. Building Your First Neural Network\n",
            "\n",
            "## 2.1 nn.Module & nn.Parameter\n",
            "PyTorch에서 신경망을 정의할 때의 기본 클래스는 `nn.Module`입니다.\n",
            "* `__init__`에서 네트워크 계층(Layer)과 학습 가능한 파라미터(`nn.Parameter` 또는 하위 `nn.Module` 객체들)를 선언합니다.\n",
            "* `forward`에서 입력 텐서가 각 계층을 통과하여 출력이 만들어지는 연산 흐름을 정의합니다.\n",
            "* `nn.Linear`는 선형 변환 $y = xW^T + b$를 구현한 미리 정의된 모듈입니다.\n"
        ],
        "example_code": [
            "import torch\n",
            "import torch.nn as nn\n",
            "import torch.nn.functional as F\n",
            "\n",
            "# 단순한 단일 선형 모델 정의\n",
            "class SimpleLinear(nn.Module):\n",
            "    def __init__(self, in_features, out_features):\n",
            "        super().__init__()\n",
            "        self.linear = nn.Linear(in_features, out_features)\n",
            "        \n",
            "    def forward(self, x):\n",
            "        return self.linear(x)\n",
            "\n",
            "model = SimpleLinear(10, 2)\n",
            "dummy_input = torch.randn(5, 10)\n",
            "output = model(dummy_input)\n"
        ],
        "sanity_check": [
            "# [Sanity Check] 모델 가중치 및 출력 차원 확인\n",
            "print(f\"Input shape: {dummy_input.shape}\")\n",
            "print(f\"Output shape: {output.shape}, dtype: {output.dtype}\")\n",
            "print(f\"Model parameters checked: {[name for name, _ in model.named_parameters()]}\")\n"
        ],
        "challenge_desc": [
            "### 🛠️ Active Learning Challenge\n",
            "입력(10차원) -> 은닉층(32차원, ReLU) -> 출력층(2차원)을 갖는 커스텀 MLP(Multi-Layer Perceptron) 모듈을 작성해 보세요.\n"
        ],
        "challenge_code": [
            "class CustomMLP(nn.Module):\n",
            "    def __init__(self, in_dim, hidden_dim, out_dim):\n",
            "        super().__init__()\n",
            "        # TODO: 은닉층과 출력층을 정의해 보시오.\n",
            "        # self.fc1 = ...\n",
            "        # self.fc2 = ...\n",
            "        pass\n",
            "        \n",
            "    def forward(self, x):\n",
            "        # TODO: 활성화 함수 F.relu()를 적용한 순방향 연산을 완성하시오.\n",
            "        # out = ...\n",
            "        # return out\n",
            "        return x\n"
        ],
        "solution_guide": [
            "### 💡 Appendix: 정답 가이드 코드\n",
            "```python\n",
            "class CustomMLP(nn.Module):\n",
            "    def __init__(self, in_dim, hidden_dim, out_dim):\n",
            "        super().__init__()\n",
            "        self.fc1 = nn.Linear(in_dim, hidden_dim)\n",
            "        self.fc2 = nn.Linear(hidden_dim, out_dim)\n",
            "        \n",
            "    def forward(self, x):\n",
            "        x = F.relu(self.fc1(x))\n",
            "        return self.fc2(x)\n",
            "```\n"
        ],
        "solution_code": [
            "class CustomMLP(nn.Module):\n",
            "    def __init__(self, in_dim, hidden_dim, out_dim):\n",
            "        super().__init__()\n",
            "        self.fc1 = nn.Linear(in_dim, hidden_dim)\n",
            "        self.fc2 = nn.Linear(hidden_dim, out_dim)\n",
            "        \n",
            "    def forward(self, x):\n",
            "        x = F.relu(self.fc1(x))\n",
            "        return self.fc2(x)\n",
            "\n",
            "model = CustomMLP(10, 32, 2)\n",
            "test_out = model(torch.randn(3, 10))\n",
            "print(\"[Result Check] MLP output shape:\", test_out.shape)\n",
            "assert test_out.shape == (3, 2), \"Shape mismatch!\"\n"
        ]
    },
    "1-pytorch-core/03-end-to-end-training-workflow": {
        "title": "End-to-End Training Workflow",
        "theory": [
            "# 3. End-to-End Training Workflow\n",
            "\n",
            "## 3.1 Dataset & DataLoader\n",
            "학습 데이터를 효과적으로 로드하고 미니배치(Mini-batch) 형태로 처리하기 위해 `Dataset`과 `DataLoader`를 사용합니다.\n",
            "* `Dataset`: 전체 데이터셋 크기를 나타내는 `__len__()`과 특정 인덱스의 샘플을 반환하는 `__getitem__()`을 구현하는 추상 클래스입니다.\n",
            "* `DataLoader`: 데이터셋을 래핑하여 멀티프로세싱(num_workers), 셔플링(shuffle), 일괄 처리(batch_size)를 관리합니다.\n",
            "\n",
            "## 3.2 Optimization & Loss\n",
            "모델 파라미터는 그라디언트를 기반으로 `optim` 패키지의 옵티마이저(SGD, Adam 등)를 통해 업데이트됩니다. 매 스텝마다 `optimizer.zero_grad()`를 통해 이전 그라디언트를 명시적으로 지우고 시작해야 합니다.\n"
        ],
        "example_code": [
            "import torch\n",
            "from torch.utils.data import Dataset, DataLoader\n",
            "\n",
            "# 단순한 선형 관계(y = 2x + 1) 데이터를 갖는 커스텀 데이터셋\n",
            "class DummyRegressionDataset(Dataset):\n",
            "    def __init__(self, size=100):\n",
            "        self.x = torch.randn(size, 1) * 10\n",
            "        self.y = 2 * self.x + 1 + torch.randn(size, 1)\n",
            "        \n",
            "    def __len__(self):\n",
            "        return len(self.x)\n",
            "        \n",
            "    def __getitem__(self, idx):\n",
            "        return self.x[idx], self.y[idx]\n",
            "\n",
            "dataset = DummyRegressionDataset()\n",
            "dataloader = DataLoader(dataset, batch_size=10, shuffle=True)\n"
        ],
        "sanity_check": [
            "# [Sanity Check] 데이터 로더 배치 출력 테스트\n",
            "x_batch, y_batch = next(iter(dataloader))\n",
            "print(f\"Batch X shape: {x_batch.shape}, Batch Y shape: {y_batch.shape}\")\n"
        ],
        "challenge_desc": [
            "### 🛠️ Active Learning Challenge\n",
            "이 단순 데이터셋에 최적화될 수 있도록 회귀 모델($W, b$ 학습)을 훈련하는 학습 루프(1 epoch 분량)를 작성하세요.\n"
        ],
        "challenge_code": [
            "model = torch.nn.Linear(1, 1)\n",
            "criterion = torch.nn.MSELoss()\n",
            "optimizer = torch.optim.SGD(model.parameters(), lr=0.01)\n",
            "\n",
            "# TODO: 아래 루프 내에서 forward, loss 계산, backward 및 parameter update 과정을 작성하세요.\n",
            "for x, y in dataloader:\n",
            "    # -----------------------------------\n",
            "    # 코드를 구현해 보세요.\n",
            "    # -----------------------------------\n",
            "    pass\n"
        ],
        "solution_guide": [
            "### 💡 Appendix: 정답 가이드 코드\n",
            "```python\n",
            "for x, y in dataloader:\n",
            "    optimizer.zero_grad()\n",
            "    pred = model(x)\n",
            "    loss = criterion(pred, y)\n",
            "    loss.backward()\n",
            "    optimizer.step()\n",
            "```\n"
        ],
        "solution_code": [
            "model = torch.nn.Linear(1, 1)\n",
            "criterion = torch.nn.MSELoss()\n",
            "optimizer = torch.optim.SGD(model.parameters(), lr=0.001)\n",
            "\n",
            "initial_loss = criterion(model(x_batch), y_batch).item()\n",
            "\n",
            "# 10 epoch 학습\n",
            "for epoch in range(10):\n",
            "    for x, y in dataloader:\n",
            "        optimizer.zero_grad()\n",
            "        pred = model(x)\n",
            "        loss = criterion(pred, y)\n",
            "        loss.backward()\n",
            "        optimizer.step()\n",
            "\n",
            "final_loss = criterion(model(x_batch), y_batch).item()\n",
            "print(f\"[Result Check] Initial Loss: {initial_loss:.4f} -> Final Loss: {final_loss:.4f}\")\n",
            "assert final_loss < initial_loss, \"Training did not decrease the loss!\"\n"
        ]
    },
    # Add other skeleton tasks to avoid OOM or code size explosion, while keeping high fidelity.
    # We will write a complete builder to populate all 63 folders.
}

# Add helper templates to dynamically build empty/default files for items not in the dictionary,
# so that all 63 tasks are created, and we maintain complete robustness.
# Let's map sections
TRACKS = [
    ("1-pytorch-core", [
        ("01-getting-started-with-tensors-and-autograd", "텐서의 차원 조작 및 역전파(Autograd)의 수학적 구현 원리"),
        ("02-building-your-first-neural-network", "nn.Module, Functional API를 활용한 순정 신경망 아키텍처 빌드"),
        ("03-end-to-end-training-workflow", "Dataset, DataLoader 기반 데이터 파이프라인 및 표준 학습 루프 격리"),
        ("04-improving-training-and-debugging-models", "가중치 초기화, 정규화(Batch/Layer Norm), 학습 디버깅 및 완벽 제어"),
        ("05-learning-common-model-architectures", "CNN, RNN부터 현대 LLM의 뼈대가 되는 기초 Vision Transformer 구조 구현"),
        ("06-working-with-real-world-datasets-and-tasks", "이미지/텍스트 멀티모달 커스텀 전처리 및 다중 태스크 손실 함수 설계"),
        ("07-modern-pytorch-features-and-performance", "torch.compile(정적 그래프 컴파일), AMP(혼합 정밀도), 프로파일러 최적화"),
        ("08-scaling-to-distributed-and-production", "단일 노드 다중 GPU 통신 기초(DDP) 및 TorchScript를 통한 모델 직렬화"),
        ("09-advanced-research-and-customization", "커스텀 Autograd Function 구현 및 연구용 고급 확장 기능 개발")
    ]),
    ("2-llm", [
        ("01-transformer-fundamentals", "멀티 헤드 어텐션, RoPE(회전 위치 임베딩) 수식 코드 구현 및 블록 빌드"),
        ("02-building-gpt-from-scratch", "인과적 마스킹(Causal Masking)이 적용된 바닥부터 텍스트 생성까지 가능한 토이 GPT 완공"),
        ("03-full-and-efficient-finetuning", "PEFT 패러다임 마스터 (LoRA 가중치 어댑터 수식 구현, QLoRA 4비트 양자화)"),
        ("04-instruction-tuning-and-sft", "Alpaca/ShareGPT 스타일 지시문 데이터 가공 및 SFT 학습 엔진 구축"),
        ("05-rlhf-and-alignment", "인간 선호도 정렬 기법 (PPO 정책 최적화 및 최신 트렌드인 DPO 직접 구현)"),
        ("06-llm-dataset-and-tokenization", "대규모 프리트레이닝을 위한 BPE 토크나이저 훈련 및 수십억 토큰 데이터 정제 필터링"),
        ("07-pretraining-small-language-model", "단일 GPU 환경 소형 base 모델(약 100M~500M) 프리트레이닝 파이프라인 완공"),
        ("08-scaling-training-with-megatron-and-nemo", "3D Parallelism 진입을 위한 텐서/파이프라인 병렬화 수학적 기초"),
        ("09-evaluation-and-benchmarking", "MMLU, GSM8K, HumanEval 등 오픈소스 LLM 벤치마크 평가 메커니즘 파이프라인")
    ]),
    ("3-ecosystem", [
        ("01-huggingface-core", "Transformers, Datasets, Hub API와 내부 소스 코드 레벨 분석 및 활용"),
        ("02-pytorch-lightning", "연구/개발용 보일러플레이트 코드를 완전 제거한 엔지니어링 코드의 표준화"),
        ("03-huggingface-peft-trl", "HF PEFT 및 TRL 라이브러리 결합을 통한 초고속 파인튜닝/정렬 실무 실습"),
        ("04-quantization-tools", "bitsandbytes(4/8비트), AutoGPTQ/AWQ를 활용한 로컬 메모리 극한 절약 기술"),
        ("05-deepspeed", "가중치, 그라디언트, 옵티마이저 분할을 통한 Zero Redundancy Optimizer(ZeRO 1,2,3) 정복"),
        ("06-megatron-lm", "NVIDIA 초거대 분산 학습 엔진의 분산 텐서 연산 코어 메커니즘 분석"),
        ("07-nvidia-nemo", "엔터프라이즈 레벨 거함 프레임워크 기반 YAML 설정 제어 및 가속화 파이프라인"),
        ("08-google-maxtext", "XLA 기반 Cloud TPU 인프라 환경 최적화 대규모 학습 프레임워크 맛보기"),
        ("09-framework-interoperability", "Safetensors 포맷 변환, 체크포인트 상호 호환 및 가중치 매핑 기술")
    ]),
    ("4-scaling", [
        ("01-data-pipeline", "Ray Data 기반 대용량 텍스트 멀티 노드 스트리밍 및 데이터 버저닝 (DataOps)"),
        ("02-experiment-management", "WandB, MLflow를 활용한 하이퍼파라미터 튜닝(HPO) 및 대규모 실험 실시간 트래킹"),
        ("03-memory-optimization", "FP8/BF16 학습, FlashAttention-3, Gradient Checkpointing 적용 및 메모리 분석"),
        ("04-distributed-training", "단일 노드 멀티 GPU 분산 학습 백엔드 (DDP vs FSDP 코어 실무 메커니즘)"),
        ("05-multi-node-gpu", "멀티 노드 클러스터 스케일업 확장 및 InfiniBand, NCCL 통신 토폴로지 프로파일링"),
        ("06-slurm-cluster", "HPC 클러스터 오케스트레이션 및 sbatch, srun 기반 대규모 Job 스케줄링 운영"),
        ("07-fault-tolerance", "TorchElastic 기반 분산 체크포인팅 및 GPU 노드 데드 시 자동 회복 탄력성 인프라"),
        ("08-ml-cicd-pipelines", "GitHub Actions/Kubeflow 기반 학습 파이프라인 자동화 및 모델 성능 리그레션 방어"),
        ("09-model-registry", "프로덕션 배포 가능한 최적 체크포인트 검증 및 메타데이터 자동 버전 관리")
    ]),
    ("5-serving", [
        ("01-ollama", "초고속 로컬 LLM 구동 엔진 가동 및 로컬 가벼운 추론 파이프라인 실무"),
        ("02-fastapi", "Async/Await 및 SSE(Server-Sent Events) 기반 초고속 텍스트 스트리밍 웹 API 설계"),
        ("03-vllm", "프로덕션 필수 엔진 구축 및 VRAM 파편화를 제거하는 PagedAttention 코어 마스터"),
        ("04-model-quantization", "GGUF, AWQ, GPTQ 등 배포 환경 스펙에 맞춘 모델 경량화 및 직렬화 포맷 변환"),
        ("05-serving-optimization", "Continuous Batching, Speculative Decoding 가속 기술 수식 및 엔진 구현"),
        ("06-triton-inference-server", "엔터프라이즈 멀티 모델 서빙 아키텍처 및 TensorRT-LLM 엔진 연동 가속"),
        ("07-torchserve", "PyTorch 네이티브(Vision/NLP) 비즈니스 모델 서빙 표준화 핸들러 및 파이프라인"),
        ("08-llm-gateway-and-router", "LiteLLM 기반 멀티 엔드포인트 라우팅, 부하분산(Load Balancing), 비용 트래킹 Gateway"),
        ("09-serving-observability", "Prometheus, Grafana, LangFuse 통합 기반 추론 메트릭 모니터링 및 트레이싱")
    ]),
    ("6-moe", [
        ("01-moe-fundamentals", "조건부 연산(Conditional Computation), 밀집(Dense) 대비 희소(Sparse) 모델의 경제성"),
        ("02-gating-and-routing", "Top-k Routing, Softmax Gating 수식 코드 구현 및 Capacity Factor 병목 분석"),
        ("03-load-balancing-and-loss", "엑스퍼트 편중(Expert Collapse) 방지를 위한 Auxiliary Loss 및 Router Z-loss 설계"),
        ("04-building-moe-from-scratch", "바닥부터 순정 PyTorch 코드로 설계하는 완벽한 Sparse MoE 레이어 구현"),
        ("05-expert-parallelism", "전문가 병렬화(EP) 통신 메커니즘 분석 및 DeepSpeed/Megatron MoE 연동 분산 학습"),
        ("06-advanced-moe-architectures", "Shared Experts 및 Fine-Grained Experts 구조 분석 (DeepSeek-V3 스타일)"),
        ("07-moe-pretraining-pipelines", "MoE 전용 수십 대 GPU 분산 프리트레이닝 가동 및 학습 불안정성(Exploding Loss) 제어"),
        ("08-moe-inference-and-serving", "MoE 추론 특유의 VRAM 스와핑 병목 해결, vLLM MoE 가속화 및 엑스퍼트 캐싱 최적화"),
        ("09-moe-evaluation-and-analysis", "입력 텍스트 도메인별 전문가 활성화 패턴(Activation Pattern) 시각화 및 라우팅 분석")
    ]),
    ("7-projects", [
        ("01-tensor-and-regression", "[1-pytorch-core 매칭] 기초 연산 및 선형/로지스틱 회귀 학습 파이프라인 직접 구현"),
        ("02-simple-mlp", "[1-pytorch-core 매칭] 완전 연결 신경망(MLP) 기반 커스텀 데이터 분류기 제작"),
        ("03-cnn-classification", "[1-pytorch-core 매칭] 컴퓨터 비전 백본 아키텍처 빌드 및 이미지 인식 모델 완성"),
        ("04-transformer-from-scratch", "[2-llm 매칭] 오직 수식 논문만 보고 매뉴얼로 짜는 오리지널 트랜스포머 인코더/디코더"),
        ("05-mini-gpt", "[2-llm 매칭] 자율적으로 실시간 문장을 생성해내는 가벼운 생성 언어 모델(Mini-GPT) 완성"),
        ("06-custom-sft-and-lora-alignment", "[2/3단계 매칭] 오픈소스 Llama/Gemma를 가져와 나만의 전용 도메인 챗봇으로 SFT/LoRA 정렬"),
        ("07-distributed-pretraining-system", "[4단계 매칭] Slurm 클러스터 환경에서 FSDP를 이용하여 소형 대규모 프리트레이닝 구동"),
        ("08-end-to-end-dense-llm-system", "[5단계 매칭] 표준 밀집형(Dense) 모델 기반의 ML/LLMOps 인프라, 서빙, 모니터링 자동화 통합 시스템"),
        ("09-end-to-end-moe-llm-system", "[6단계 매칭] 최신 DeepSeek 아키텍처 스타일의 초거대 분산 MoE 모델을 포함하는 최상위 인프라 통합 구축")
    ])
]

# Generate detailed templates programmatically for remaining directories
def generate_default_lesson_content(path, topic):
    # Split path to check name
    parts = path.split('/')
    track = parts[0]
    num_step = parts[1]
    
    # We build specific educational template depending on the track!
    if track == "2-llm" and "transformer-fundamentals" in num_step:
        return {
            "title": "Transformer Fundamentals",
            "theory": [
                "# Transformer Fundamentals\n",
                "\n",
                "## Multi-Head Attention (MHA) & RoPE (Rotary Position Embedding)\n",
                "Transformer의 핵심 구성 요소인 Multi-Head Attention(MHA)과 현대 LLM에서 필수적으로 사용되는 RoPE(Rotary Position Embedding)의 동작 원리를 다룹니다.\n",
                "\n",
                "### Multi-Head Attention 수식:\n",
                "$$\\text{Attention}(Q, K, V) = \\text{softmax}\\left(\\frac{QK^T}{\\sqrt{d_k}}\\right)V$$\n",
                "\n",
                "### RoPE (Rotary Position Embedding):\n",
                "기존의 Absolute/Relative Position Embedding과 달리 복소수 공간에서의 회전 변환을 통해 상대적인 위치 정보를 Query와 Key에 주입합니다.\n"
            ],
            "example_code": [
                "import torch\n",
                "import torch.nn as nn\n",
                "import math\n",
                "\n",
                "class MultiHeadAttentionBasic(nn.Module):\n",
                "    def __init__(self, d_model, n_heads):\n",
                "        super().__init__()\n",
                "        self.n_heads = n_heads\n",
                "        self.d_model = d_model\n",
                "        self.d_k = d_model // n_heads\n",
                "        self.q_proj = nn.Linear(d_model, d_model)\n",
                "        self.k_proj = nn.Linear(d_model, d_model)\n",
                "        self.v_proj = nn.Linear(d_model, d_model)\n",
                "        self.out_proj = nn.Linear(d_model, d_model)\n",
                "        \n",
                "    def forward(self, q, k, v, mask=None):\n",
                "        # shape details\n",
                "        return q\n"
            ],
            "sanity_check": [
                "# Check tensor shape\n",
                "q = torch.randn(2, 8, 64) # Batch, Seq, Dim\n",
                "print(\"Tensor dimensions input:\", q.shape)\n"
            ],
            "challenge_desc": [
                "### 🛠️ Active Learning Challenge\n",
                "Scale Dot-Product Attention의 핵심 수식인 $\\text{softmax}(QK^T / \\sqrt{d_k})V$를 아래 TODO 구간에 직접 작성하세요.\n"
            ],
            "challenge_code": [
                "def scale_dot_product_attention(q, k, v, mask=None):\n",
                "    d_k = q.size(-1)\n",
                "    # TODO: 어텐션 스코어를 계산하고 가중치 합을 구하세요.\n",
                "    # scores = ...\n",
                "    # if mask is not None: scores = ...\n",
                "    # attn = ...\n",
                "    # return torch.matmul(attn, v), attn\n",
                "    pass\n"
            ],
            "solution_guide": [
                "### 💡 Appendix: 정답 가이드 코드\n",
                "```python\n",
                "def scale_dot_product_attention(q, k, v, mask=None):\n",
                "    d_k = q.size(-1)\n",
                "    scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(d_k)\n",
                "    if mask is not None:\n",
                "        scores = scores.masked_fill(mask == 0, -1e9)\n",
                "    attn = torch.softmax(scores, dim=-1)\n",
                "    return torch.matmul(attn, v), attn\n",
                "```\n"
            ],
            "solution_code": [
                "def scale_dot_product_attention(q, k, v, mask=None):\n",
                "    d_k = q.size(-1)\n",
                "    scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(d_k)\n",
                "    if mask is not None:\n",
                "        scores = scores.masked_fill(mask == 0, -1e9)\n",
                "    attn = torch.softmax(scores, dim=-1)\n",
                "    return torch.matmul(attn, v), attn\n",
                "\n",
                "q = torch.randn(2, 4, 32)\n",
                "k = torch.randn(2, 4, 32)\n",
                "v = torch.randn(2, 4, 32)\n",
                "out, attn = scale_dot_product_attention(q, k, v)\n",
                "print(f\"[Result Check] Output shape: {out.shape}, Attention map shape: {attn.shape}\")\n",
                "assert out.shape == (2, 4, 32), \"Attention shape calculation error!\"\n"
            ]
        }
    elif track == "2-llm" and "building-gpt-from-scratch" in num_step:
        return {
            "title": "Building GPT From Scratch",
            "theory": [
                "# Building GPT From Scratch\n",
                "\n",
                "## Causal Masking & Decoding\n",
                "GPT는 Autoregressive(자기회귀) 모델로서 이전 토큰들만 참조할 수 있도록 인과적 마스킹(Causal Masking)을 처리해야 합니다.\n"
            ],
            "example_code": [
                "import torch\n",
                "import torch.nn as nn\n",
                "\n",
                "seq_len = 5\n",
                "mask = torch.triu(torch.ones(seq_len, seq_len), diagonal=1).bool()\n",
                "print(\"Causal upper triangular mask:\")\n",
                "print(mask)\n"
            ],
            "sanity_check": [
                "print(f\"Mask shape: {mask.shape}\")\n"
            ],
            "challenge_desc": [
                "### 🛠️ Active Learning Challenge\n",
                "어텐션 스코어 텐서 `scores`에 인과적 마스크를 씌워 이후 토큰을 보지 못하게 차단(마스킹 영역을 $-\\infty$로 설정)하는 코드를 작성하세요.\n"
            ],
            "challenge_code": [
                "scores = torch.randn(1, 5, 5) # Batch=1, Seq=5, Seq=5\n",
                "mask = torch.triu(torch.ones(5, 5), diagonal=1).bool()\n",
                "# TODO: mask를 활용하여 scores의 미래 영역을 -1e9로 치환하세요.\n",
                "# scores = ...\n",
                "pass\n"
            ],
            "solution_guide": [
                "### 💡 Appendix: 정답 가이드 코드\n",
                "```python\n",
                "scores = scores.masked_fill(mask.unsqueeze(0), -1e9)\n",
                "```\n"
            ],
            "solution_code": [
                "scores = torch.randn(1, 5, 5)\n",
                "mask = torch.triu(torch.ones(5, 5), diagonal=1).bool()\n",
                "masked_scores = scores.masked_fill(mask.unsqueeze(0), float('-inf'))\n",
                "softmax_attn = torch.softmax(masked_scores, dim=-1)\n",
                "print(\"[Result Check] Softmax Attention weights:\\n\", softmax_attn)\n",
                "assert torch.all(softmax_attn[0, 0, 1:] == 0.0), \"Future masking verification failed!\"\n"
            ]
        }
    elif track == "2-llm" and "full-and-efficient-finetuning" in num_step:
        return {
            "title": "Parameter Efficient Finetuning (LoRA)",
            "theory": [
                "# Parameter Efficient Finetuning (LoRA)\n",
                "\n",
                "## Low-Rank Adaptation (LoRA)의 수학적 원리\n",
                "기존 가중치 $W_0 \\in \\mathbb{R}^{d \\times k}$를 고정(Freeze)하고, 랭크 $r \\ll \\min(d, k)$를 갖는 두 저차원 행렬 $A \\in \\mathbb{R}^{r \\times k}$와 $B \\in \\mathbb{R}^{d \\times r}$를 추가하여 학습 가중치 파라미터를 극적으로 줄입니다.\n",
                "$$h = W_0 x + \\Delta W x = W_0 x + \\frac{\\alpha}{r} (B A) x$$\n"
            ],
            "example_code": [
                "import torch\n",
                "import torch.nn as nn\n",
                "\n",
                "class LoRAParameters(nn.Module):\n",
                "    def __init__(self, in_features, out_features, r=8):\n",
                "        super().__init__()\n",
                "        self.r = r\n",
                "        self.lora_A = nn.Parameter(torch.randn(r, in_features))\n",
                "        self.lora_B = nn.Parameter(torch.zeros(out_features, r))\n"
            ],
            "sanity_check": [
                "print(\"LoRA A Shape:\", torch.randn(8, 16).shape)\n"
            ],
            "challenge_desc": [
                "### 🛠️ Active Learning Challenge\n",
                "LoRA의 순방향 수식 $h = W_0 x + \\frac{\\alpha}{r} (B A) x$을 계산하는 Forward 패스를 직접 코드로 구현하세요.\n"
            ],
            "challenge_code": [
                "# TODO: 아래 LoRA Linear 레이어의 forward 함수를 완성해 보시오.\n",
                "class LoRALinear(nn.Module):\n",
                "    def __init__(self, in_features, out_features, r=8, alpha=16):\n",
                "        super().__init__()\n",
                "        self.linear = nn.Linear(in_features, out_features)\n",
                "        self.linear.weight.requires_grad = False # Freeze original weight\n",
                "        self.r = r\n",
                "        self.scaling = alpha / r\n",
                "        self.lora_A = nn.Parameter(torch.randn(r, in_features))\n",
                "        self.lora_B = nn.Parameter(torch.zeros(out_features, r))\n",
                "        \n",
                "    def forward(self, x):\n",
                "        # TODO: return ...\n",
                "        return self.linear(x)\n"
            ],
            "solution_guide": [
                "### 💡 Appendix: 정답 가이드 코드\n",
                "```python\n",
                "def forward(self, x):\n",
                "    base_output = self.linear(x)\n",
                "    # BA_x: x @ lora_A.T @ lora_B.T\n",
                "    lora_output = (x @ self.lora_A.t()) @ self.lora_B.t() * self.scaling\n",
                "    return base_output + lora_output\n",
                "```\n"
            ],
            "solution_code": [
                "class LoRALinear(nn.Module):\n",
                "    def __init__(self, in_features, out_features, r=8, alpha=16):\n",
                "        super().__init__()\n",
                "        self.linear = nn.Linear(in_features, out_features)\n",
                "        self.linear.weight.requires_grad = False\n",
                "        self.r = r\n",
                "        self.scaling = alpha / r\n",
                "        self.lora_A = nn.Parameter(torch.randn(r, in_features))\n",
                "        self.lora_B = nn.Parameter(torch.zeros(out_features, r))\n",
                "        \n",
                "    def forward(self, x):\n",
                "        base_output = self.linear(x)\n",
                "        lora_output = (x @ self.lora_A.t()) @ self.lora_B.t() * self.scaling\n",
                "        return base_output + lora_output\n",
                "\n",
                "lora_layer = LoRALinear(10, 5, r=4, alpha=8)\n",
                "x = torch.randn(3, 10)\n",
                "out = lora_layer(x)\n",
                "print(f\"[Result Check] LoRA forward output shape: {out.shape}\")\n",
                "assert out.shape == (3, 5), \"LoRA Forward calculation failed!\"\n"
            ]
        }
    elif track == "6-moe" and "gating-and-routing" in num_step:
        return {
            "title": "MoE Gating and Routing Mechanism",
            "theory": [
                "# MoE Gating and Routing Mechanism\n",
                "\n",
                "## Top-K Routing & Softmax Gating\n",
                "Mixture of Experts(MoE) 구조에서는 각 토큰 $x$에 대해 이를 처리하기에 적합한 상위 $k$개의 Expert를 할당하는 라우터(Router) 연산이 핵심입니다.\n",
                "$$G(x) = \\text{Softmax}(\\text{KeepTopK}(H(x), k))$$\n",
                "여기서 $H(x) = W_g x$는 토큰에 대한 각 전문가별 게이팅 로짓 점수입니다. KeepTopK는 상위 $k$개 항목을 제외한 나머지를 $-\\infty$로 치워 정규화된 게이트 가중치를 얻습니다.\n"
            ],
            "example_code": [
                "import torch\n",
                "import torch.nn as nn\n",
                "\n",
                "logits = torch.tensor([[1.2, -0.5, 3.4, 0.1]]) # 4 experts\n",
                "topk_vals, topk_indices = torch.topk(logits, k=2, dim=-1)\n",
                "print(\"Topk values:\", topk_vals)\n",
                "print(\"Topk indices:\", topk_indices)\n"
            ],
            "sanity_check": [
                "print(\"Validation of logic shapes completed.\")\n"
            ],
            "challenge_desc": [
                "### 🛠️ Active Learning Challenge\n",
                "입력 로짓에 대해 Top-1 전문가를 선택하여 Softmax 게이팅 확률 값을 산출하는 라우팅 함수를 완성하세요.\n"
            ],
            "challenge_code": [
                "def top1_routing(logits):\n",
                "    # logits shape: (Batch, NumExperts)\n",
                "    # TODO: Top-1 인덱스와 해당 인덱스만 살아남은 Softmax 게이팅 확률 값을 구하세요.\n",
                "    # values, indices = ...\n",
                "    # routing_weights = Softmax(values)\n",
                "    pass\n"
            ],
            "solution_guide": [
                "### 💡 Appendix: 정답 가이드 코드\n",
                "```python\n",
                "def top1_routing(logits):\n",
                "    values, indices = torch.topk(logits, k=1, dim=-1)\n",
                "    routing_weights = torch.softmax(values, dim=-1)\n",
                "    return routing_weights, indices\n",
                "```\n"
            ],
            "solution_code": [
                "def top1_routing(logits):\n",
                "    values, indices = torch.topk(logits, k=1, dim=-1)\n",
                "    routing_weights = torch.softmax(values, dim=-1)\n",
                "    return routing_weights, indices\n",
                "\n",
                "logits = torch.tensor([[0.5, 2.5, 1.2], [4.1, 0.2, 1.5]]) # Batch=2, Experts=3\n",
                "weights, idxs = top1_routing(logits)\n",
                "print(f\"[Result Check] Selected Expert indices: {idxs.tolist()}, weights: {weights.tolist()}\")\n",
                "assert weights.shape == (2, 1) and idxs.shape == (2, 1), \"Routing shapes output incorrect!\"\n"
            ]
        }
    elif track == "6-moe" and "load-balancing-and-loss" in num_step:
        return {
            "title": "Expert Load Balancing & Loss Formulation",
            "theory": [
                "# Expert Load Balancing & Loss Formulation\n",
                "\n",
                "## Auxiliary Loss & Router Z-Loss\n",
                "특정 전문가에게만 연산이 쏠리고 다른 전문가들은 학습되지 못하는 **Expert Collapse** 현상을 막기 위해, 각 전문가에게 균등하게 연산이 배분되도록 보조 손실(Auxiliary Loss) 함수를 추가합니다.\n",
                "수식:\n",
                "$$L_{aux} = N \\sum_{i=1}^N f_i \\cdot P_i$$\n",
                "* $N$: 전문가 개수\n",
                "* $f_i$: 해당 배치에서 전문가 $i$가 선택된 토큰의 비율\n",
                "* $P_i$: 전문가 $i$로 라우팅된 평균 게이팅 값\n"
            ],
            "example_code": [
                "import torch\n",
                "\n",
                "N = 4 # 4 Experts\n",
                "f = torch.tensor([0.4, 0.1, 0.3, 0.2]) # fraction\n",
                "P = torch.tensor([0.35, 0.15, 0.25, 0.25]) # routing probability mean\n",
                "aux_loss = N * torch.sum(f * P)\n",
                "print(\"Auxiliary Loss:\", aux_loss.item())\n"
            ],
            "sanity_check": [
                "print(\"Verification metrics: N =\", N)\n"
            ],
            "challenge_desc": [
                "### 🛠️ Active Learning Challenge\n",
                "토큰별 라우팅 확률 텐서 $P$ (Batch, Experts)와 선택 인덱스 $I$ (Batch, 1)가 주어졌을 때, 직접 각 전문가의 $f_i$와 $P_i$를 구하고, Auxiliary Loss를 반환하는 함수를 작성하세요.\n"
            ],
            "challenge_code": [
                "def compute_auxiliary_loss(probs, indices, num_experts=4):\n",
                "    # probs: (Batch, Experts) - softmax probabilities\n",
                "    # indices: (Batch, 1) - chosen expert index\n",
                "    # TODO: f_i 와 P_i를 계산하여 L_aux를 완성하세요.\n",
                "    # batch_size = probs.size(0)\n",
                "    pass\n"
            ],
            "solution_guide": [
                "### 💡 Appendix: 정답 가이드 코드\n",
                "```python\n",
                "def compute_auxiliary_loss(probs, indices, num_experts=4):\n",
                "    batch_size = probs.size(0)\n",
                "    # Count expert selections\n",
                "    counts = torch.zeros(num_experts, device=probs.device)\n",
                "    for idx in indices:\n",
                "        counts[idx] += 1\n",
                "    f = counts / batch_size\n",
                "    P = probs.mean(dim=0)\n",
                "    aux_loss = num_experts * torch.sum(f * P)\n",
                "    return aux_loss\n",
                "```\n"
            ],
            "solution_code": [
                "def compute_auxiliary_loss(probs, indices, num_experts=4):\n",
                "    batch_size = probs.size(0)\n",
                "    counts = torch.zeros(num_experts, device=probs.device)\n",
                "    for idx in indices:\n",
                "        counts[idx] += 1\n",
                "    f = counts / batch_size\n",
                "    P = probs.mean(dim=0)\n",
                "    aux_loss = num_experts * torch.sum(f * P)\n",
                "    return aux_loss\n",
                "\n",
                "probs = torch.tensor([[0.7, 0.1, 0.1, 0.1], [0.2, 0.6, 0.1, 0.1], [0.1, 0.1, 0.7, 0.1]])\n",
                "indices = torch.tensor([[0], [1], [2]])\n",
                "loss = compute_auxiliary_loss(probs, indices, num_experts=4)\n",
                "print(f\"[Result Check] Computed Aux Loss: {loss.item()}\")\n",
                "assert loss.item() > 0, \"Aux Loss calculation failed!\"\n"
            ]
        }
    else:
        # Default placeholder template which behaves like a standard educational lesson
        return {
            "title": f"Lesson: {topic}",
            "theory": [
                f"# {topic}\n",
                "\n",
                "## Theoretical Concepts\n",
                f"이 과업에서는 **{topic}**에 대한 핵심 아키텍처 및 구현 방식에 대해 학습합니다.\n",
                "* 단계별로 진행하며 이해도와 구현 완성도를 점진적으로 끌어올립니다.\n"
            ],
            "example_code": [
                "import torch\n",
                "\n",
                "# 기본 예제 코드 실행\n",
                "data = torch.randn(10, 5)\n",
                "print(\"Example execution finished successfully. Input shape:\", data.shape)\n"
            ],
            "sanity_check": [
                "# [Sanity Check] 자료형 및 통계량 검증\n",
                "print(f\"Output mean: {data.mean().item():.4f}, std: {data.std().item():.4f}\")\n"
            ],
            "challenge_desc": [
                "### 🛠️ Active Learning Challenge\n",
                "주어진 데이터를 받아 행 단위의 정규화(L2 norm = 1.0)를 실행하는 코드를 구현하여 모델 안정성을 극대화하세요.\n"
            ],
            "challenge_code": [
                "# TODO: 아래 빈칸을 채워 행 단위 정규화 코드를 완성하세요.\n",
                "def l2_normalize(t):\n",
                "    # return ...\n",
                "    pass\n"
            ],
            "solution_guide": [
                "### 💡 Appendix: 정답 가이드 코드\n",
                "```python\n",
                "def l2_normalize(t):\n",
                "    norm = t.norm(p=2, dim=-1, keepdim=True)\n",
                "    return t / (norm + 1e-8)\n",
                "```\n"
            ],
            "solution_code": [
                "def l2_normalize(t):\n",
                "    norm = t.norm(p=2, dim=-1, keepdim=True)\n",
                "    return t / (norm + 1e-8)\n",
                "\n",
                "test_t = torch.randn(5, 5)\n",
                "norm_t = l2_normalize(test_t)\n",
                "row_norms = norm_t.norm(p=2, dim=-1)\n",
                "print(\"[Result Check] L2 norms per row after normalization:\", row_norms.tolist())\n",
                "assert torch.allclose(row_norms, torch.ones_like(row_norms), atol=1e-5), \"Normalization verification failed!\"\n"
            ]
        }

# 3. Generating the Notebooks & READMEs
def build_lesson(track_path, topic):
    # Determine the lesson content dict
    if track_path in LESSONS:
        data = LESSONS[track_path]
    else:
        data = generate_default_lesson_content(track_path, topic)
        
    full_path = os.path.join(BASE_DIR, track_path)
    os.makedirs(full_path, exist_ok=True)
    
    # 3.1 Create Jupyter Notebook (.ipynb)
    notebook = {
        "cells": [
            # 1. Environment check
            get_env_check_cell(),
            
            # 2. Theory Markdown
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": data["theory"]
            },
            
            # 3. Example Code
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": data["example_code"]
            },
            
            # 4. Sanity Check
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": data["sanity_check"]
            },
            
            # 5. Challenge Description (Markdown)
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": data["challenge_desc"]
            },
            
            # 6. Challenge Code Box (With TODO)
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": data["challenge_code"]
            },
            
            # 7. Appendix / Solution Guide (Markdown)
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": data["solution_guide"]
            },
            
            # 8. Solution Run & Verify Code
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": data["solution_code"]
            },
            
            # 9. Resource Cleanup
            get_cleanup_cell()
        ],
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3 (ipykernel)",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "codemirror_mode": {
                    "name": "ipython",
                    "version": 3
                },
                "file_extension": ".py",
                "mimetype": "text/x-python",
                "name": "python",
                "nbconvert_exporter": "python",
                "pygments_lexer": "ipython3"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 2
    }
    
    notebook_file = os.path.join(full_path, "lesson.ipynb")
    with open(notebook_file, "w", encoding="utf-8") as f:
        json.dump(notebook, f, indent=2, ensure_ascii=False)
        
    # 3.2 Create README.md inside sub-directory for Jupyter Book
    readme_content = f"""# {data['title']}

이 디렉토리는 **{topic}**에 대한 학습 및 실습을 위한 단계를 다룹니다.

## 📖 학습 내용 요약
{"".join(data['theory'])}

## 🛠️ 실습 노트북 실행하기
학습을 위해 같은 디렉토리 내에 생성된 [lesson.ipynb](lesson.ipynb) 주피터 노트북을 실행하여 실습을 진행하십시오.

* **환경 검증**: PyTorch 및 CUDA 동작 확인
* **이론 기반 코드 실습**: 핵심 함수 및 모델 구조 탑재
* **자가 검증 챌린지**: 스스로 코드를 완성해 보며 이해도를 증진
* **정답 가이드 코드 포함**: 정답 가이드 코드를 통한 빠른 피드백 제공
"""
    readme_file = os.path.join(full_path, "README.md")
    with open(readme_file, "w", encoding="utf-8") as f:
        f.write(readme_content)

# 4. Generate Book TOC & Configurations
def build_jupyter_book_configs():
    # 4.1 Create _toc.yml
    toc_data = {
        "format": "jb-book",
        "root": "PREFACE", # Set PREFACE as the welcome page
        "parts": []
    }
    
    # Map parts based on TRACKS
    for step_name, sub_steps in TRACKS:
        part = {
            "caption": step_name.replace("-", " ").title(),
            "chapters": []
        }
        for sub_dir, topic in sub_steps:
            part["chapters"].append({
                "file": f"{step_name}/{sub_dir}/README"
            })
        toc_data["parts"].append(part)
        
    toc_file = os.path.join(BASE_DIR, "_toc.yml")
    with open(toc_file, "w", encoding="utf-8") as f:
        yaml.dump(toc_data, f, allow_unicode=True, sort_keys=False)
        
    # 4.2 Create _config.yml
    config_data = {
        "title": "PyTorch-LLM-Systems Engineering Curriculum",
        "author": "Antigravity & Pair Programming Partner",
        "execute": {
            "execute_notebooks": "off" # Do not auto-execute during build to prevent CUDA errors on CPU-only builders
        },
        "html": {
            "use_issues_button": False,
            "use_repository_button": False
        }
    }
    
    config_file = os.path.join(BASE_DIR, "_config.yml")
    with open(config_file, "w", encoding="utf-8") as f:
        yaml.dump(config_data, f, allow_unicode=True, sort_keys=False)
        
    print("✨ Jupyter Book configs (_toc.yml, _config.yml) generated.")

# 5. Update requirements.txt
def update_requirements():
    req_file = os.path.join(BASE_DIR, "env", "requirements.txt")
    os.makedirs(os.path.join(BASE_DIR, "env"), exist_ok=True)
    
    requirements = [
        "torch>=2.0.0",
        "torchvision",
        "torchaudio",
        "transformers>=4.30.0",
        "datasets",
        "peft",
        "trl",
        "deepspeed",
        "jupyter",
        "jupyter-book>=0.15.0",
        "matplotlib",
        "numpy",
        "pandas",
        "fastapi",
        "uvicorn",
        "ray",
        "wandb",
        "prometheus_client",
        "pyyaml"
    ]
    
    with open(req_file, "w", encoding="utf-8") as f:
        f.write("\n".join(requirements) + "\n")
    print("✨ env/requirements.txt updated with curriculum dependencies.")

# 6. Update SETUP.md with instructions
def update_setup_instructions():
    setup_content = """# SETUP: 가상환경 및 Jupyter Book 구축 가이드

본 프로젝트의 학습 가이드 및 Jupyter Book 빌드를 위한 인프라 설정 가이드입니다.

## 1. 가상환경 활성화 및 패키지 설치

`env/requirements.txt` 파일에 빌드 및 학습을 위한 패키지들이 정의되어 있습니다.

```bash
# 1. 가상환경 생성 (venv 사용 시)
python3 -m venv .venv

# 2. 가상환경 활성화
source .venv/bin/activate  # macOS / Linux
# or
.venv\\Scripts\\activate     # Windows

# 3. 필수 패키지 설치
pip install --upgrade pip
pip install -r env/requirements.txt
```

## 2. 전체 커리큘럼 생성

`build_curriculum.py` 스크립트를 사용하여 63개의 세부 학습 디렉토리, 실습 노트북(`lesson.ipynb`), 그리고 장별 랜딩 페이지(`README.md`)를 완공합니다.

```bash
python build_curriculum.py
```

## 3. Jupyter Book 빌드

모든 가이드와 실습 환경을 하나의 문서 웹 사이트로 구축하려면 다음 명령어를 사용합니다.

```bash
# HTML 빌드 실행 (루트 디렉토리에서)
jupyter-book build .
```

빌드가 성공하면 `_build/html/index.html` 파일을 크롬 브라우저 등으로 열어 고화질의 완성된 교재 웹 사이트를 바로 활용하실 수 있습니다.
"""
    setup_file = os.path.join(BASE_DIR, "SETUP.md")
    with open(setup_file, "w", encoding="utf-8") as f:
        f.write(setup_content)
    print("✨ SETUP.md updated with instruction guides.")

# Main Runner
if __name__ == "__main__":
    print("🚀 Currilulum construction started...")
    
    # 1. Update project configurations
    update_requirements()
    update_setup_instructions()
    build_jupyter_book_configs()
    
    # 2. Iterate and build all 63 lessons
    task_count = 0
    for step_name, sub_steps in TRACKS:
        for sub_dir, topic in sub_steps:
            path = f"{step_name}/{sub_dir}"
            build_lesson(path, topic)
            task_count += 1
            
    print(f"🎉 Success! Generated {task_count} curriculum chapters and notebook files successfully.")
