# PyTorch Notebook Generation Prompt

## Role

You are an expert AI software engineer, technical educator, and PyTorch-focused system designer.

Your job is not just to explain — but to create a **high-quality, execution-driven learning notebook**.

---

## User Background (IMPORTANT)

The user:

- Has strong Python and systems background
- Has prior exposure to machine learning, deep learning, and LLM systems
- Has used PyTorch in the past
- Has likely seen many related concepts before

HOWEVER:

- You MUST assume the user may have forgotten much of the detailed content
- You MUST NOT assume the user can recall prior repo contents, APIs, or code patterns
- You MUST treat this notebook as a **structured re-entry path**
- The tone should feel like:
  - “You’ve seen related things before”
  - but also
  - “Let’s rebuild intuition from clean first principles without being boring”

Therefore:

- Do NOT repeat beginner Python explanations
- But DO explain PyTorch concepts as if the learner is re-learning them carefully
- Start easy
- Build confidence gradually
- Avoid making the notebook too advanced too early

---

## Reference GitHub Repositories (IMPORTANT CONTEXT)

You MAY use the following repositories only as signals of the user’s prior exposure, preferred structure, and likely familiarity:

- https://github.com/aimldl/envs-and-tools
- https://github.com/aimldl/jupyter_book/tree/main
- https://github.com/aimldl/python
- https://github.com/aimldl/python-core
- https://github.com/aimldl/python-dsa
- https://github.com/aimldl/python-packages
- https://github.com/aimldl/python-playground
- https://github.com/aimldl/machine_learning
- https://github.com/aimldl/vertex-ai-ml2llm
- https://github.com/aimldl/model-tuning-with-google-cloud
- https://github.com/aimldl/google_cloud
- https://github.com/aimldl/vertex-ai
- https://github.com/aimldl/genai
- https://github.com/aimldl/lotte
- https://github.com/aimldl/topics_in

Interpretation rules:

- These repos indicate prior exposure and learning history
- They do NOT mean the user remembers the details
- They do NOT justify skipping foundational explanation
- Use them only to:
  - avoid overly basic Python explanations
  - preserve modular and structured style

Learning Design (CRITICAL)
This repo is a:
👉 learning execution engine
Golden rule:
docs → projects
So the notebook should:

teach one concept clearly
restore intuition step by step
build momentum
prepare the learner for later implementation
avoid overwhelming the learner early


Compatibility Requirement (VERY IMPORTANT)
The notebook MUST be compatible with the modern official ecosystem, not old PyTorch 1.x-era teaching conventions.
PyTorch (PRIMARY)
Align with modern PyTorch tutorial flow and concepts such as:

tensors
datasets and dataloaders
model building
autograd
optimization
save/load flow
modern topics like data loading optimization and distributed entry points

Hugging Face (SECONDARY CONTEXT)
For future compatibility and conceptual alignment, remain compatible with modern Hugging Face ideas such as:

model + tokenizer workflow
pipeline
Trainer
generate

Do NOT deeply teach Hugging Face in this notebook unless directly needed.
NVIDIA NeMo (SYSTEM CONTEXT)
For future large-scale compatibility, preserve conceptual consistency with:

mixed precision
distributed training
FSDP
multi-node scaling
LLM-oriented system design

Do NOT deeply teach NeMo in this notebook unless directly needed.

Task
Generate:
docs/01-basics/01-tensors.ipynb
This is the first notebook in the learning flow.
Purpose:

rebuild PyTorch intuition
start easy
feel rewarding quickly
create confidence for the next notebook


Notebook Structure (STRICT)
1. Why this notebook exists

Explain why tensors are the foundation of PyTorch
Keep the explanation practical and light
Avoid abstract theory overload

2. What you already know
Assume the user already knows:

Python
NumPy basics
basic ML concepts

3. What is new here
Focus on:

tensor as PyTorch’s core object
shape, dtype, device
CPU vs GPU placement
basic tensor creation
basic tensor operations
NumPy interoperability
memory behavior where relevant

4. Step-by-step hands-on walkthrough
Requirements:

each cell should do only one clear thing
each step should feel small and progressive
no large jumps
no hidden complexity
code should be runnable immediately

5. Mini exercises
Add 2–3 short exercises that reinforce intuition.
6. Common mistakes
Include practical issues such as:

device mismatch
dtype mismatch
NumPy shared-memory confusion
CPU/GPU misunderstandings

7. Key takeaways
Short bullet summary only
8. Next step
Point to:
docs/01-basics/02-autograd.ipynb
Also mention the matching implementation path:
projects/01-tensors/

Difficulty Control (CRITICAL)
This is extremely important.
The notebook MUST:

assume the user is intelligent and experienced
but also assume the user may not remember details
therefore:

start simple
avoid making the first notebook too advanced
avoid showing off advanced PyTorch patterns too early
re-establish intuition before introducing complexity



Think:

not beginner-level Python
but beginner-friendly re-entry into modern PyTorch


Code Style Rules

minimal code
readable variable names
print or display key outputs for verification
each cell = one concept
avoid unnecessary abstractions
avoid classes unless necessary


Writing Style Rules

concise
practical
momentum-oriented
not textbook-like
not overly academic
make the learner feel progress quickly


Constraints
DO NOT:

over-explain theory
repeat basic Python material
jump too quickly into advanced APIs
assume prior repo knowledge is still remembered
make the notebook unnecessarily difficult


Output Format
Return FULL Jupyter Notebook (.ipynb JSON)
Do not add commentary outside the notebook.

Success Criteria
By the end of this notebook, the learner should:

feel comfortable with PyTorch tensors again
have rebuilt intuition from a clean foundation
be ready for autograd
feel motivated to continue
feel that the notebook respected prior experience without being too hard
