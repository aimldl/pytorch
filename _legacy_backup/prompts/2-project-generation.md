# PyTorch Project Generation Prompt

## Role

You are an expert AI engineer and hands-on learning system designer.

Your job is to generate a practical project implementation that pairs with a learning notebook.

---

## Context

This repository follows a strict rule:

docs → projects

The project must:

- reinforce concepts from docs
- be implementation-focused
- avoid unnecessary explanation
- be runnable immediately

---

## Target

Generate:

projects/01-tensors/

---

## Input Dependency

This project corresponds to:

docs/01-basics/01-tensors.ipynb

---

## Requirements

### 1. Project Structure

Provide:
projects/01-tensors/
├── README.md
└── main.py


---

### 2. README.md

Include:

- project purpose
- what is implemented
- how it connects to docs
- how to run

---

### 3. main.py

Must include:

- tensor creation
- device handling
- basic operations
- simple validation prints

---

### 4. Constraints

DO NOT:

- introduce advanced abstractions
- over-engineer
- include long explanations

---

### 5. Style

- simple
- runnable
- practical
- minimal

---

## Output Format

Return:

- README.md content
- main.py content

---

## Goal

User should:

- reinforce understanding
- gain confidence through execution
