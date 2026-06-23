# pipeline.py
import os
import sys
import time
import re
import yaml
import logging
import argparse
from google import genai

# =====================================================================
# 1. 로깅 (Logging) 설정
# =====================================================================
logging.basicConfig(
    filename='pipeline.log',
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)

# =====================================================================
# 2. 마크다운 파싱 및 YAML 생성 (Parse & Generate Manifest)
# =====================================================================
def parse_directory_structure(file_path="DIRECTORY_STRUCTURE.md"):
    tasks = []
    current_step_dir = None
    task_id = 1
    
    with open(file_path, "r", encoding="utf-8") as f:
        lines = f.readlines()

    for line in lines:
        line = line.strip()
        # "### 1-pytorch-core" 와 같은 헤더 감지
        if line.startswith("### "):
            match = re.match(r"^### (\d+-[a-zA-Z0-9-]+)", line)
            if match:
                current_step_dir = match.group(1)
            else:
                current_step_dir = None
            continue

        # 테이블 내역 감지
        if current_step_dir and line.startswith("|"):
            if "---" in line or "세부 디렉토리" in line:
                continue
            parts = [p.strip() for p in line.split("|")]
            if len(parts) >= 3:
                sub_dir = parts[1].replace("`", "").strip()
                topic = parts[2].strip()
                if sub_dir and topic:
                    tasks.append({
                        "id": task_id,
                        "path": f"{current_step_dir}/{sub_dir}",
                        "topic": topic,
                        "status": "pending"  # 초기 상태는 무조건 pending
                    })
                    task_id += 1
    return tasks

def generate_manifest(md_path="DIRECTORY_STRUCTURE.md", yaml_path="manifest.yaml"):
    if os.path.exists(yaml_path):
        print(f"⚠️ 이미 '{yaml_path}' 파일이 존재합니다. 덮어쓰시려면 기존 파일을 삭제하세요.")
        return

    tasks = parse_directory_structure(md_path)
    if not tasks:
        print("❌ 파싱할 태스크가 없습니다. 형식을 확인하세요.")
        return

    with open(yaml_path, "w", encoding="utf-8") as f:
        yaml.dump({"tasks": tasks}, f, allow_unicode=True, sort_keys=False)
    
    msg = f"✨ [1단계 완료] {yaml_path} 파일이 생성되었습니다. (총 {len(tasks)}개 태스크)"
    print(msg)
    logging.info(msg)

# =====================================================================
# 3. 파이프라인 실행 및 이력 관리 (Execute & Resume)
# =====================================================================
def run_pipeline(yaml_path="manifest.yaml"):
    if not os.path.exists(yaml_path):
        print(f"❌ '{yaml_path}' 파일이 없습니다. '--parse' 옵션을 먼저 실행하세요.")
        return

    if not os.environ.get("GEMINI_API_KEY"):
        print("❌ 에러: GEMINI_API_KEY 환경 변수가 설정되지 않았습니다.")
        sys.exit(1)

    with open(yaml_path, "r", encoding="utf-8") as f:
        manifest = yaml.safe_load(f)

    tasks = manifest.get("tasks", [])
    client = genai.Client()
    
    prompt_file = "flow_safe_prompt.md"
    with open(prompt_file, "r", encoding="utf-8") as f:
        prompt_template = f.read()

    print("🚀 [2단계] Antigravity 파이프라인 가동 시작...")
    logging.info("Pipeline execution started.")

    for task in tasks:
        # 상태 확인: completed면 스킵 (멱등성 확보)
        if task["status"] == "completed":
            print(f"⏭️ [Skip] Task {task['id']} ({task['path']}) - 이미 완료됨")
            continue
            
        print(f"🔄 [Run] Task {task['id']} 생성 중: {task['path']}")
        final_prompt = prompt_template.replace("{{TARGET_PATH}}", task["path"]).replace("{{TARGET_TOPIC}}", task["topic"])
        
        try:
            # API 호출
            response = client.models.generate_content(
                model='gemini-2.5-pro',
                contents=final_prompt,
            )

            # 디렉토리 및 파일 생성
            os.makedirs(task["path"], exist_ok=True)
            output_file = os.path.join(task["path"], "README.md")
            with open(output_file, "w", encoding="utf-8") as f:
                f.write(response.text)

            # 성공 시 상태 업데이트 및 로깅
            task["status"] = "completed"
            logging.info(f"Task {task['id']} completed: {task['path']}")
            print(f"   ✅ 완료!")

        except Exception as e:
            # 실패 시 상태 업데이트 및 에러 로깅
            task["status"] = "failed"
            error_msg = f"Task {task['id']} failed: {e}"
            logging.error(error_msg)
            print(f"   ❌ 에러 발생: {e} (다음 태스크로 넘어갑니다)")
            
        # [핵심] 한 사이클이 끝날 때마다 YAML 파일을 즉시 덮어써서 상태를 저장 (Checkpoint)
        with open(yaml_path, "w", encoding="utf-8") as f:
            yaml.dump(manifest, f, allow_unicode=True, sort_keys=False)
            
        time.sleep(1) # API Rate Limit 방어

    print("🎉 파이프라인 사이클이 종료되었습니다. pipeline.log를 확인하세요.")
    logging.info("Pipeline execution cycle finished.\n" + "="*50)

# =====================================================================
# CLI 라우팅
# =====================================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Antigravity Curriculum Pipeline")
    parser.add_argument("--parse", action="store_true", help="마크다운을 파싱하여 manifest.yaml을 생성합니다.")
    parser.add_argument("--run", action="store_true", help="manifest.yaml을 읽어 API를 호출하고 문서를 생성합니다.")
    
    args = parser.parse_args()

    if args.parse:
        generate_manifest()
    elif args.run:
        run_pipeline()
    else:
        parser.print_help()