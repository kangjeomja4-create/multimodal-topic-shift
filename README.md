# YouTube Blog Generator

유튜브 URL을 입력받아 영상 자막을 수집하고, 그 내용을 바탕으로 출처가 포함된 블로그 글 Markdown 파일을 생성하는 스크립트입니다.

## 준비

- Python 3.9+
- `youtube-transcript-api` 설치
- `OPENAI_API_KEY` 환경변수 또는 `.env` 파일 설정

```powershell
python -m pip install youtube-transcript-api
```

`.env` 파일을 쓰고 싶다면 프로젝트 폴더에 `.env`를 만들고 아래처럼 넣으면 됩니다.

```env
OPENAI_API_KEY=your_openai_api_key_here
```

예시 파일은 [`.env.example`](c:\cursor\codex_blog\.env.example) 에 있습니다.

## 실행 예시

```powershell
python .\src\youtube_blog_generator.py `
  --url "https://www.youtube.com/watch?v=dQw4w9WgXcQ" `
  --output "blog_post.md"
```

PowerShell 세션에 직접 넣어도 됩니다.

```powershell
$env:OPENAI_API_KEY="YOUR_API_KEY"
python .\src\youtube_blog_generator.py `
  --url "https://www.youtube.com/watch?v=dQw4w9WgXcQ" `
  --output "blog_post.md"
```

## 동작 방식

1. YouTube URL에서 영상 ID를 추출합니다.
2. 영상 페이지에서 제목, 채널명, 자막 트랙 정보를 읽습니다.
3. 자막을 텍스트로 정리합니다.
4. OpenAI API로 블로그 글을 생성합니다.
5. Markdown 파일로 저장합니다.

## 자막이 없을 때

영상에 자막이 없거나 가져오지 못하면 `--transcript-file` 옵션으로 직접 준비한 텍스트를 넣을 수 있습니다.

```powershell
python .\src\youtube_blog_generator.py `
  --url "https://www.youtube.com/watch?v=VIDEO_ID" `
  --transcript-file ".\transcript.txt" `
  --output "blog_post.md"
```

## 추가 옵션

- `--language ko`: 선호 자막 언어 코드
- `--tone "친절하고 전문적인 설명형"`: 원하는 글 톤
- `--length "중간 길이"`: 원하는 글 분량
- `--model "gpt-5.4"`: 사용할 OpenAI 모델
- `--save-transcript ".\transcript.txt"`: 정리된 자막 저장
## Multimodal Topic Shift Detector

다화자 회의 영상에서 텍스트, 음성, 시각, 화자 상호작용 특징을 결합해 주제 전환 구간을 분류하는 기준 코드입니다.

### 준비

- Python 3.9+
- `torch`, `numpy`, `scikit-learn`, `opencv-python`, `librosa`

```powershell
python -m pip install torch numpy scikit-learn opencv-python librosa
```

### 입력 포맷

`turns.jsonl` 예시는 아래와 같습니다.

```json
{"meeting_id":"m1","start":0.0,"end":4.8,"speaker_id":"A","text":"이번 분기 매출부터 먼저 볼게요.","label":0}
{"meeting_id":"m1","start":4.9,"end":8.1,"speaker_id":"B","text":"좋습니다. 그리고 채용 계획도 같이 봐야 합니다.","label":1}
{"meeting_id":"m1","start":8.3,"end":12.0,"speaker_id":"A","text":"그럼 인력 계획으로 넘어가겠습니다.","label":0}
```

- `label=1`: 현재 turn이 주제 전환 시작점
- `label=0`: 주제 유지
- 추론만 할 때는 `label` 없이 사용 가능

### 학습

```powershell
python .\src\multimodal_topic_shift_detector.py `
  --mode train `
  --turns .\turns.jsonl `
  --audio .\meeting.wav `
  --video .\meeting.mp4 `
  --model-path .\models\topic_shift_model.pt
```

### 추론

```powershell
python .\src\multimodal_topic_shift_detector.py `
  --mode predict `
  --turns .\turns.jsonl `
  --audio .\meeting.wav `
  --video .\meeting.mp4 `
  --model-path .\models\topic_shift_model.pt `
  --output .\outputs\topic_shift_predictions.jsonl
```

`--output`을 생략하면 기본으로 `outputs/YYYY-MM-DD/topic_shift_predictions.jsonl`에 저장됩니다.

### 특징 구성

- 텍스트: TF-IDF unigram/bigram
- 음성: RMS, ZCR, spectral centroid/bandwidth, MFCC 평균
- 시각: 밝기 변화, 프레임 간 motion, HSV 히스토그램
- 대화 구조: pause, speaker change, 최근 화자 다양성, 발화 길이
- 담화 단서: 이전/다음 turn과의 텍스트 유사도

## Meeting Turn Builder

회의 비디오나 오디오에서 발화 전사와 화자 분리를 수행해 `turns.jsonl`을 생성합니다. 생성된 결과는 `src/multimodal_topic_shift_detector.py` 입력으로 바로 사용할 수 있습니다.

### 추가 준비

- `ffmpeg`
- `faster-whisper`
- `pyannote.audio`
- Hugging Face 토큰

```powershell
python -m pip install faster-whisper pyannote.audio
```

### 실행 예시

```powershell
python .\src\meeting_turn_builder.py `
  --input .\meeting.mp4 `
  --output .\turns.jsonl `
  --meeting-id team_sync_01 `
  --wav-output .\meeting_16k.wav `
  --whisper-model small `
  --language ko `
  --device cpu `
  --hf-token YOUR_HF_TOKEN
```

`--output`/`--wav-output`을 생략하면 기본으로 `outputs/YYYY-MM-DD/` 아래에 저장됩니다.

YouTube URL도 입력으로 사용할 수 있습니다. 이 경우 `yt-dlp`가 필요합니다.

```powershell
python .\src\meeting_turn_builder.py `
  --input "https://www.youtube.com/watch?v=VIDEO_ID" `
  --hf-token YOUR_HF_TOKEN
```

### 출력 포맷

```json
{"meeting_id":"team_sync_01","start":0.0,"end":6.2,"speaker_id":"SPEAKER_00","text":"오늘 일정부터 먼저 정리하겠습니다."}
```

## Topic Shift Report

예측 결과 JSONL을 사람이 검토하기 쉬운 Markdown 리포트로 변환합니다.

### 실행 예시

```powershell
python .\src\topic_shift_report.py `
  --input .\outputs\topic_shift_predictions.jsonl `
  --output .\outputs\topic_shift_report.md `
  --min-probability 0.6 `
  --top-k 10
```

`--output`을 생략하면 기본으로 `outputs/YYYY-MM-DD/topic_shift_report.md`에 저장됩니다.

### 전체 흐름

1. `src/meeting_turn_builder.py`로 화자별 발화 turn 생성
2. `src/multimodal_topic_shift_detector.py`로 주제 전환 예측
3. `src/topic_shift_report.py`로 사람이 읽는 타임라인 리포트 생성

## Streamlit App

업로드 기반 웹 UI로 전체 파이프라인을 한 번에 실행할 수 있습니다.

### 추가 준비

- `streamlit`

```powershell
python -m pip install -r .\requirements.txt
```

### 실행 예시

```powershell
streamlit run .\src\topic_shift_app.py
```

또는 Windows에서는 아래 배치 파일로 설치와 실행을 한 번에 처리할 수 있습니다.

```powershell
.\run_app.bat
```

### 앱에서 하는 일

1. 회의 비디오 또는 오디오 업로드
2. 화자 분리와 전사로 `turns.jsonl` 생성
3. 학습된 모델로 주제 전환 예측
4. Markdown 리포트와 JSONL 결과 다운로드

## Batch Shortcuts

반복 실행이 많다면 아래 배치 파일을 사용할 수 있습니다.

### 고정 버전 설치

```powershell
python -m pip install -r .\requirements-lock.txt
```

### 모델 학습

```powershell
.\train_model.bat data\sample_meeting_turns.jsonl meeting.wav meeting.mp4 models\topic_shift_model.pt
```

### 예측 + 리포트 생성

```powershell
.\predict_report.bat turns.jsonl meeting_16k.wav meeting.mp4 models\topic_shift_model.pt
```

### Turns 생성 (배치)

```powershell
.\build_turns.bat meeting.mp4 YOUR_HF_TOKEN
```

배치 실행 시 로그는 `outputs/` 아래에 자동 저장됩니다.

인자를 생략하면 현재 폴더에서 `meeting.*` 또는 첫 번째 미디어 파일을 자동 탐색하며, `HF_TOKEN` 환경변수가 필요합니다.

### 로그와 정리

- `build_turns.bat`, `predict_report.bat`, `train_model.bat`, `run_app.bat` 실행 시 로그가 `outputs/` 아래에 저장됩니다.
- 출력 파일을 정리하려면:

```powershell
.\clean_outputs.bat
```

- 전체 `outputs` 폴더까지 제거하려면:

```powershell
.\clean_outputs.bat all
```

- 특정 날짜 범위만 정리하려면:

```powershell
.\clean_outputs.bat 2026-03-01 2026-03-18
```

### 무인자 실행

- `train_model.bat`, `predict_report.bat`는 인자를 생략하면 샘플 기본값으로 실행합니다.
- `build_turns.bat`도 인자 없이 실행 가능하며, 자동 탐색된 미디어와 `HF_TOKEN`을 사용합니다.

### 출력 인덱스

`outputs/index.md`에 날짜별 결과 요약이 자동으로 갱신됩니다.

## Module Mode

패키지 모드로도 실행할 수 있습니다.

```powershell
python -m src meeting_turn_builder --input .\meeting.mp4 --hf-token YOUR_HF_TOKEN
python -m src topic_shift_detector --mode predict --turns .\turns.jsonl --model-path .\models\topic_shift_model.pt
python -m src topic_shift_report --input .\outputs\topic_shift_predictions.jsonl
python -m src topic_shift_app
python -m src youtube_blog_generator --url "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
```
