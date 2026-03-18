import argparse
import html
import os
import re
import sys
from pathlib import Path
from typing import List, Optional
from urllib.parse import parse_qs, urlparse

import requests
from openai import OpenAI
from youtube_transcript_api import YouTubeTranscriptApi


USER_AGENT = "Mozilla/5.0 (compatible; YouTubeBlogGenerator/1.0)"
DEFAULT_MODEL = "gpt-5.4"


def load_env_file(env_path: Path) -> None:
    if not env_path.exists():
        return

    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue

        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()

        if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
            value = value[1:-1]

        if key and key not in os.environ:
            os.environ[key] = value


def fetch_text(url: str, params: Optional[dict] = None, timeout: int = 30) -> str:
    response = requests.get(
        url,
        params=params,
        timeout=timeout,
        headers={"User-Agent": USER_AGENT},
    )
    response.raise_for_status()
    response.encoding = response.encoding or "utf-8"
    return response.text


def extract_video_id(url: str) -> str:
    parsed = urlparse(url.strip())
    host = parsed.netloc.lower()

    if host in {"youtu.be"}:
        return parsed.path.strip("/").split("/")[0]

    if "youtube.com" in host:
        if parsed.path == "/watch":
            return parse_qs(parsed.query).get("v", [""])[0]
        if parsed.path.startswith("/shorts/") or parsed.path.startswith("/embed/"):
            return parsed.path.strip("/").split("/")[1]

    raise ValueError("지원하지 않는 YouTube URL 형식입니다.")


def extract_meta_content(html_text: str, attr: str, value: str) -> str:
    pattern = rf'<meta\s+{attr}="{re.escape(value)}"\s+content="([^"]*)"'
    match = re.search(pattern, html_text, re.IGNORECASE)
    return html.unescape(match.group(1)).strip() if match else ""


def extract_title(html_text: str) -> str:
    title = extract_meta_content(html_text, "property", "og:title")
    if title:
        return title

    match = re.search(r"<title>(.*?)</title>", html_text, re.IGNORECASE | re.DOTALL)
    if match:
        return html.unescape(match.group(1)).replace("- YouTube", "").strip()
    return ""


def extract_channel_name(html_text: str) -> str:
    patterns = [
        r'"ownerChannelName":"([^"]+)"',
        r'"channelName":"([^"]+)"',
        r'<link itemprop="name" content="([^"]+)"',
        r'"author":"([^"]+)"',
    ]
    for pattern in patterns:
        match = re.search(pattern, html_text)
        if match:
            return html.unescape(match.group(1)).strip()
    return ""


def fetch_transcript(video_id: str, preferred_languages: List[str]) -> tuple[str, str]:
    api = YouTubeTranscriptApi()
    transcript = api.fetch(video_id, languages=preferred_languages, preserve_formatting=False)
    full_text = " ".join(snippet.text.replace("\n", " ").strip() for snippet in transcript)
    return full_text.strip(), getattr(transcript, "language_code", "")


def normalize_transcript(text: str) -> str:
    text = re.sub(r"\[[^\]]+\]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def load_manual_transcript(path: Optional[str]) -> str:
    if not path:
        return ""
    return Path(path).read_text(encoding="utf-8").strip()


def collect_video_data(url: str, transcript_file: Optional[str], language_hint: str) -> dict:
    video_id = extract_video_id(url)
    watch_url = f"https://www.youtube.com/watch?v={video_id}"
    watch_html = fetch_text(watch_url)

    title = extract_title(watch_html)
    channel_name = extract_channel_name(watch_html)

    preferred_languages = [language_hint]
    if language_hint != "ko":
        preferred_languages.append("ko")
    if "en" not in preferred_languages:
        preferred_languages.append("en")

    transcript = ""
    transcript_language = ""
    try:
        transcript, transcript_language = fetch_transcript(video_id, preferred_languages)
    except Exception:
        transcript = ""

    if not transcript:
        transcript = load_manual_transcript(transcript_file)

    transcript = normalize_transcript(transcript)
    if not transcript:
        raise RuntimeError(
            "자막을 찾지 못했습니다. --transcript-file 옵션으로 직접 자막을 제공해 주세요."
        )

    return {
        "video_id": video_id,
        "watch_url": watch_url,
        "title": title,
        "channel_name": channel_name,
        "transcript": transcript,
        "transcript_language": transcript_language,
    }


def build_prompt(video_data: dict, tone: str, target_length: str) -> str:
    return f"""
다음 YouTube 영상 내용을 바탕으로 한국어 블로그 글을 작성해줘.

요구사항:
- 자연스러운 블로그 글 형식으로 작성
- 과장된 표현은 줄이고 정보 전달 중심으로 작성
- 제목, 도입부, 본문을 포함하고 본문 소제목 3~5개 구성
- 출처 섹션에 반드시 원본 영상 제목과 URL을 포함
- 자막을 그대로 길게 복붙하지 말고 요약과 해설 형태로 작성
- 확인되지 않은 내용은 추정하지 말고 자막 근거 범위만 사용
- 문체: {tone}
- 분량: {target_length}
- Markdown 형식으로 출력

영상 정보:
- 제목: {video_data["title"] or "제목 미확인"}
- 채널: {video_data["channel_name"] or "채널 미확인"}
- URL: {video_data["watch_url"]}
- 자막 언어: {video_data["transcript_language"] or "미확인"}

자막 원문:
{video_data["transcript"][:12000]}
""".strip()


def generate_blog_markdown(
    client: OpenAI,
    model: str,
    video_data: dict,
    tone: str,
    target_length: str,
) -> str:
    prompt = build_prompt(video_data, tone, target_length)
    response = client.responses.create(
        model=model,
        reasoning={"effort": "medium"},
        instructions=(
            "당신은 한국어 블로그 콘텐츠 작가입니다. "
            "입력된 자막 내용을 바탕으로 신뢰도 높은 블로그 글을 작성하고, "
            "출처를 명확히 표기하세요."
        ),
        input=prompt,
        max_output_tokens=2200,
    )
    return response.output_text.strip()


def make_default_output_path(title: str, video_id: str) -> Path:
    base = title or f"youtube_blog_{video_id}"
    safe = re.sub(r'[<>:"/\\|?*]+', "", base)
    safe = re.sub(r"\s+", "_", safe).strip("._")
    safe = safe[:80] or f"youtube_blog_{video_id}"
    return Path(f"{safe}.md")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="YouTube URL을 바탕으로 출처가 포함된 블로그 Markdown 파일을 생성합니다."
    )
    parser.add_argument("--url", required=True, help="YouTube 영상 URL")
    parser.add_argument(
        "--output",
        help="생성할 Markdown 파일 경로. 생략하면 영상 제목 기반으로 자동 생성",
    )
    parser.add_argument(
        "--transcript-file",
        help="YouTube 자막을 가져오지 못할 때 사용할 자막 텍스트 파일 경로",
    )
    parser.add_argument(
        "--language",
        default="ko",
        help="선호 자막 언어 코드 (기본값 ko)",
    )
    parser.add_argument(
        "--tone",
        default="차분하고 전문적인 설명체",
        help="블로그 문체 설명",
    )
    parser.add_argument(
        "--length",
        default="중간 길이",
        help="요청할 글 길이 설명",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"OpenAI 모델명 (기본값 {DEFAULT_MODEL})",
    )
    parser.add_argument(
        "--save-transcript",
        help="정제된 자막 텍스트를 별도 파일로 저장할 경로",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    load_env_file(Path(".env"))
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("오류: OPENAI_API_KEY 환경변수 또는 .env 설정이 필요합니다.", file=sys.stderr)
        return 1

    try:
        video_data = collect_video_data(args.url, args.transcript_file, args.language)
    except requests.RequestException as exc:
        print(f"네트워크 오류: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"영상 정보 수집 오류: {exc}", file=sys.stderr)
        return 1

    if args.save_transcript:
        Path(args.save_transcript).write_text(video_data["transcript"], encoding="utf-8")

    output_path = Path(args.output) if args.output else make_default_output_path(
        video_data["title"], video_data["video_id"]
    )

    try:
        client = OpenAI(api_key=api_key)
        markdown = generate_blog_markdown(
            client=client,
            model=args.model,
            video_data=video_data,
            tone=args.tone,
            target_length=args.length,
        )
    except Exception as exc:
        print(f"블로그 생성 오류: {exc}", file=sys.stderr)
        return 1

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(markdown + "\n", encoding="utf-8")

    print(f"완료: {output_path}")
    print(f"출처 영상: {video_data['watch_url']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
