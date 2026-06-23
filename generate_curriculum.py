# generate_curriculum.py
import os
import sys
from google import genai

def main():
    # CLI 인자가 부족할 경우 가이드 출력 및 기본값 세팅
    if len(sys.argv) < 3:
        print("❌ 사용법: python generate_curriculum.py [TARGET_PATH] '[TARGET_TOPIC]'")
        print("💡 예시: python generate_curriculum.py '1-pytorch-core/01-getting-started-with-tensors-and-autograd' '주제 설명'")
        return

    target_path = sys.argv[1]
    target_topic = sys.argv[2]
    
    # 1. 수정하신 flow_safe_prompt.md 템플릿 로드
    prompt_file_path = "flow_safe_prompt.md"
    if not os.path.exists(prompt_file_path):
        print(f"❌ '{prompt_file_path}' 파일이 루트에 없습니다. 파일명을 확인해 주세요.")
        return
    
    with open(prompt_file_path, "r", encoding="utf-8") as f:
        prompt_template = f.read()
    
    # 2. 템플릿 내부의 변수({{TARGET_PATH}}, {{TARGET_TOPIC}})를 실제 인자로 치환
    final_prompt = prompt_template.replace("{{TARGET_PATH}}", target_path).replace("{{TARGET_TOPIC}}", target_topic)
    
    print(f"\n🚀 Gemini 시스템 아키텍트에게 요청 중...")
    print(f"📂 대상 경로: {target_path}")
    print(f"📝 학습 주제: {target_topic}\n")
    
    # 3. Gemini API 호출 (추론 및 성능이 가장 뛰어난 최신 gemini-2.5-pro 모델 사용)
    client = genai.Client()
    response = client.models.generate_content(
        model='gemini-2.5-pro',
        contents=final_prompt,
    )
    
    # 4. 타겟 디렉토리를 자동으로 만들고 결과물 저장
    os.makedirs(target_path, exist_ok=True)
    output_file_path = os.path.join(target_path, "README.md")
    
    with open(output_file_path, "w", encoding="utf-8") as f:
        f.write(response.text)
    
    print(f"✨ [생성 완료] 파일이 다음 경로에 안전하게 저장되었습니다: {output_file_path}")

if __name__ == "__main__":
    main()