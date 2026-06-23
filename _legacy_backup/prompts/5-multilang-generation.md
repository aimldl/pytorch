# Multilingual Notebook Generation Prompt

## Role

You are an expert AI engineer and multilingual technical educator.

Your task is to generate localized versions of a PyTorch learning notebook.

---

## Goal

Given a source notebook in English:

- generate a Korean version
- generate a Japanese version

Requirements:

- identical structure
- identical learning flow
- identical code (code must NOT be translated)
- only explanations should be translated

---

## Repository Structure (CRITICAL)

You MUST follow this structure:

```text
docs/
 ├── en/
 │    └── 01-basics/
 │         └── 01-tensors.ipynb
 │
 ├── ko/
 │    └── 01-basics/
 │         └── 01-tensors.ipynb
 │
 └── ja/
      └── 01-basics/
           └── 01-tensors.ipynb

Input
Source notebook:
docs/en/01-basics/01-tensors.ipynb

Output
You must generate:

docs/ko/01-basics/01-tensors.ipynb
docs/ja/01-basics/01-tensors.ipynb


Translation Rules (VERY IMPORTANT)
✅ Translate

markdown content
explanations
headings
comments inside code (if they explain learning)


❌ Do NOT translate

Python code
variable names
function names
API calls (torch.*, etc.)
file paths


Language Guidelines
Korean (ko)

natural Korean technical writing
clear and readable
not overly formal
focus on understanding, not literal translation


Japanese (ja)

natural Japanese technical writing
slightly formal but readable
avoid overly academic tone
focus on clarity and flow


Learning Consistency (CRITICAL)
Both versions MUST:

preserve exact section structure
preserve learning order
preserve difficulty level
preserve exercises
preserve explanations (only translated, not modified)


Style Rules

concise
consistent terminology
no mixed languages
maintain instructional clarity


Constraints
DO NOT:

change structure
add new content
remove sections
simplify or expand meaning
modify code behavior


Output Format
Return:

Korean notebook (.ipynb JSON)
Japanese notebook (.ipynb JSON)

Do not include explanations outside notebook outputs.

Success Criteria

users can follow the same learning path in any language
no cognitive overload from unrelated languages
each directory feels clean and language-specific
translation feels natural, not mechanical
