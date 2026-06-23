# _autogen/compile-notebooks.py
import os
import sys
import time
import re
import yaml
import json
import logging
import argparse
from google import genai

# =====================================================================
# 0. 경로 설정 (프로젝트 루트 및 자동 생성 툴킷 경로)
# =====================================================================
AUTOGEN_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(AUTOGEN_DIR, ".."))

# 자원 경로 정의 (알파벳 정렬 순서 고려)
PROMPT_FILE_PATH = os.path.join(AUTOGEN_DIR, "blueprint-prompt.md")
YAML_FILE_PATH = os.path.join(AUTOGEN_DIR, "curriculum.yaml")
LOG_FILE_PATH = os.path.join(AUTOGEN_DIR, "process.log")
MD_FILE_PATH = os.path.join(ROOT_DIR, "DIRECTORY_STRUCTURE.md")

# =====================================================================
# 1. 로깅 (Logging) 설정
# =====================================================================
logging.basicConfig(
    filename=LOG_FILE_PATH,
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)

# =====================================================================
# 2. 마크다운 -> 주피터 노트북 (.ipynb) 변환 컴파일러
# =====================================================================
def compile_to_ipynb(md_text):
    cells = []
    lines = md_text.splitlines(keepends=True)
    current_lines = []
    in_code_block = False
    
    for line in lines:
        cleaned = line.strip()
        if cleaned.startswith("```python"):
            if current_lines:
                cells.append({"cell_type": "markdown", "metadata": {}, "source": current_lines})
                current_lines = []
            in_code_block = True
            continue
        elif cleaned.startswith("```") and in_code_block:
            if current_lines:
                cells.append({
                    "cell_type": "code",
                    "execution_count": None,
                    "metadata": {},
                    "outputs": [],
                    "source": current_lines
                })
                current_lines = []
            in_code_block = False
            continue
            
        if (cleaned.startswith("```markdown") or cleaned == "```") and not in_code_block:
            continue
            
        current_lines.append(line)
        
    if current_lines:
        cell_type = "code" if in_code_block else "markdown"
        cell_data = {"cell_type": cell_type, "metadata": {}, "source": current_lines}
        if cell_type == "code":
            cell_data["execution_count"] = None
            cell_data["outputs"] = []
        cells.append(cell_data)

    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"}
        },
        "nbformat": 4,
        "nbformat_minor": 2
    }

# =====================================================================
# 3. 명세 파일 파서 및 커리큘럼 생성
# =====================================================================
def parse_directory_structure():
    tasks = []
    current_step_dir = None
    task_id = 1
    
    if not os.path.exists(MD_FILE_PATH):
        print(f"❌ 에러: 명세 파일('{MD_FILE_PATH}')이 존재하지 않습니다.")
        sys.exit(1)

    with open(MD_FILE_PATH, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or "#" not in line: continue
            parts = line.split("#", 1)
            tree_part, topic = parts[0].strip(), parts[1].strip()
            match = re.search(r'([\w\d\-]+)/?$', tree_part)
            if not match: continue
            dir_name = match.group(1).rstrip('/')
            
            if re.match(r'^\d+-[a-zA-Z]', dir_name):
                current_step_dir = dir_name
                continue
            if current_step_dir and re.match(r'^\d{2}-', dir_name):
                tasks.append({"id": task_id, "path": f"{current_step_dir}/{dir_name}", "topic": topic, "status": "pending"})
                task_id += 1
    return tasks

def generate_curriculum_manifest():
    if os.path.exists(YAML_FILE_PATH):
        print(f"⚠️ 이미 명세 파일이 존재합니다: {YAML_FILE_PATH}")
        return
    tasks = parse_directory_structure()
    with open(YAML_FILE_PATH, "w", encoding="utf-8") as f:
        yaml.dump({"tasks": tasks}, f, allow_unicode=True, sort_keys=False, explicit_start=True)
    print(f"✨ [커리큘럼 명세 생성 완료] {YAML_FILE_PATH}")

# =====================================================================
# 4. 컴파일 실행 루프
# =====================================================================
def run_compilation():
    if not os.path.exists(YAML_FILE_PATH):
        print(f"❌ 명세 파일 없음. '--parse' 실행 필요.")
        return

    with open(YAML_FILE_PATH, "r", encoding="utf-8") as f:
        manifest = yaml.safe_load(f)

    tasks = manifest.get("tasks", [])
    client = genai.Client()
    
    with open(PROMPT_FILE_PATH, "r", encoding="utf-8") as f:
        prompt_template = f.read()

    print(f"🚀 Antigravity 컴파일러 가동 -> 커리큘럼 노트북 안전 생성 중")

    for task in tasks:
        if task["status"] == "completed": continue
            
        print(f"run  🔄 Task {task['id']} 컴파일 중: {task['path']}")
        final_prompt = prompt_template.replace("{{TARGET_PATH}}", task["path"]).replace("{{TARGET_TOPIC}}", task["topic"])
        full_target_dir = os.path.join(ROOT_DIR, task["path"])
        
        try:
            response = client.models.generate_content(model='gemini-2.5-pro', contents=final_prompt)
            os.makedirs(full_target_dir, exist_ok=True)
            notebook_data = compile_to_ipynb(response.text)
            
            with open(os.path.join(full_target_dir, "notebook.ipynb"), "w", encoding="utf-8") as f:
                json.dump(notebook_data, f, ensure_ascii=False, indent=1)

            task["status"] = "completed"
            logging.info(f"Task {task['id']} compiled successfully: {task['path']}")
            print(f"      ✅ 빌드 완료!")

        except Exception as e:
            task["status"] = "failed"
            logging.error(f"Task {task['id']} failed: {e}")
            print(f"      ❌ 에러: {e}")
            
        with open(YAML_FILE_PATH, "w", encoding="utf-8") as f:
            yaml.dump(manifest, f, allow_unicode=True, sort_keys=False, explicit_start=True)
        time.sleep(1)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Antigravity Notebook Compiler")
    parser.add_argument("--parse", action="store_true")
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    if args.parse: generate_curriculum_manifest()
    elif args.run: run_compilation()
    else: parser.print_help()