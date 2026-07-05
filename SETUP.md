# SETUP: 가상환경 및 Jupyter Book 구축 가이드

본 프로젝트의 학습 가이드 및 Jupyter Book 빌드를 위한 인프라 설정 가이드입니다.

## 1. 가상환경 활성화 및 패키지 설치

`env/requirements.txt` 파일에 빌드 및 학습을 위한 패키지들이 정의되어 있습니다.

```bash
# 1. 가상환경 생성 (venv 사용 시)
python3 -m venv .venv

# 2. 가상환경 활성화
source .venv/bin/activate  # macOS / Linux
# or
.venv\Scripts\activate     # Windows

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
