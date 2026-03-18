import argparse
import json
import math
import subprocess
from datetime import date
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
from faster_whisper import WhisperModel
from pyannote.audio import Pipeline


@dataclass
class Segment:
    start: float
    end: float
    text: str
    speaker_id: Optional[str] = None


def ensure_audio(input_path: Path, output_wav_path: Path, sample_rate: int = 16000) -> Path:
    if input_path.suffix.lower() == ".wav" and input_path == output_wav_path:
        return input_path

    output_wav_path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        "ffmpeg",
        "-y",
        "-i",
        str(input_path),
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        str(output_wav_path),
    ]
    subprocess.run(command, check=True, capture_output=True)
    return output_wav_path


def is_youtube_url(value: str) -> bool:
    lowered = value.lower()
    return lowered.startswith("http") and ("youtube.com" in lowered or "youtu.be" in lowered)


def download_youtube_audio(url: str, output_audio_path: Path) -> Path:
    output_audio_path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        "yt-dlp",
        "-x",
        "--audio-format",
        "wav",
        "--audio-quality",
        "0",
        "-o",
        str(output_audio_path),
        url,
    ]
    subprocess.run(command, check=True, capture_output=True)
    return output_audio_path


def transcribe(audio_path: Path, model_name: str, language: str, device: str) -> List[Segment]:
    model = WhisperModel(model_name, device=device, compute_type="float16" if device == "cuda" else "int8")
    segments, _ = model.transcribe(
        str(audio_path),
        language=language,
        vad_filter=True,
        word_timestamps=False,
        beam_size=5,
    )

    items: List[Segment] = []
    for seg in segments:
        text = (seg.text or "").strip()
        if not text:
            continue
        items.append(Segment(start=float(seg.start), end=float(seg.end), text=text))
    return items


def diarize(audio_path: Path, hf_token: str) -> List[Segment]:
    pipeline = Pipeline.from_pretrained("pyannote/speaker-diarization-3.1", use_auth_token=hf_token)
    diarization = pipeline(str(audio_path))
    items: List[Segment] = []
    for turn, _, speaker in diarization.itertracks(yield_label=True):
        items.append(
            Segment(
                start=float(turn.start),
                end=float(turn.end),
                text="",
                speaker_id=str(speaker),
            )
        )
    return items


def overlap_ratio(a_start: float, a_end: float, b_start: float, b_end: float) -> float:
    overlap = max(0.0, min(a_end, b_end) - max(a_start, b_start))
    duration = max(1e-6, a_end - a_start)
    return overlap / duration


def assign_speakers(asr_segments: Sequence[Segment], diar_segments: Sequence[Segment]) -> List[Segment]:
    aligned: List[Segment] = []
    for seg in asr_segments:
        best_speaker = "UNKNOWN"
        best_score = -1.0
        for diar in diar_segments:
            score = overlap_ratio(seg.start, seg.end, diar.start, diar.end)
            if score > best_score:
                best_score = score
                best_speaker = diar.speaker_id or "UNKNOWN"
        aligned.append(
            Segment(
                start=seg.start,
                end=seg.end,
                text=seg.text,
                speaker_id=best_speaker,
            )
        )
    return aligned


def merge_consecutive_turns(segments: Sequence[Segment], max_gap: float = 0.8) -> List[Segment]:
    if not segments:
        return []

    merged: List[Segment] = [segments[0]]
    for seg in segments[1:]:
        prev = merged[-1]
        same_speaker = prev.speaker_id == seg.speaker_id
        short_gap = seg.start - prev.end <= max_gap
        if same_speaker and short_gap:
            merged[-1] = Segment(
                start=prev.start,
                end=seg.end,
                text=(prev.text + " " + seg.text).strip(),
                speaker_id=prev.speaker_id,
            )
        else:
            merged.append(seg)
    return merged


def split_long_turns(segments: Sequence[Segment], max_duration: float = 20.0) -> List[Segment]:
    results: List[Segment] = []
    for seg in segments:
        duration = seg.end - seg.start
        if duration <= max_duration or len(seg.text.split()) < 8:
            results.append(seg)
            continue

        chunks = max(2, int(math.ceil(duration / max_duration)))
        text_tokens = seg.text.split()
        token_splits = np.array_split(text_tokens, chunks)
        boundaries = np.linspace(seg.start, seg.end, num=chunks + 1)
        for index, token_chunk in enumerate(token_splits):
            text = " ".join(token_chunk).strip()
            if not text:
                continue
            results.append(
                Segment(
                    start=float(boundaries[index]),
                    end=float(boundaries[index + 1]),
                    text=text,
                    speaker_id=seg.speaker_id,
                )
            )
    return results


def write_jsonl(segments: Sequence[Segment], output_path: Path, meeting_id: str) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for seg in segments:
            item: Dict[str, object] = {
                "meeting_id": meeting_id,
                "start": round(seg.start, 3),
                "end": round(seg.end, 3),
                "speaker_id": seg.speaker_id or "UNKNOWN",
                "text": seg.text,
            }
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")


def build_turns(args: argparse.Namespace) -> None:
    if is_youtube_url(args.input):
        output_dir = Path(args.output).parent
        output_dir.mkdir(parents=True, exist_ok=True)
        youtube_audio_path = output_dir / "youtube_audio.wav"
        source_path = download_youtube_audio(args.input, youtube_audio_path)
    else:
        source_path = Path(args.input)
    output_path = Path(args.output)
    working_audio = Path(args.wav_output)
    ensure_audio(source_path, working_audio)

    asr_segments = transcribe(
        audio_path=working_audio,
        model_name=args.whisper_model,
        language=args.language,
        device=args.device,
    )
    diar_segments = diarize(working_audio, args.hf_token)
    aligned = assign_speakers(asr_segments, diar_segments)
    merged = merge_consecutive_turns(aligned, max_gap=args.max_gap)
    turns = split_long_turns(merged, max_duration=args.max_duration)
    write_jsonl(turns, output_path, args.meeting_id)
    print(f"turn_count={len(turns)}")
    print(f"saved={args.output}")


def default_output_dir() -> Path:
    return Path("outputs") / date.today().isoformat()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="회의 오디오/비디오에서 Whisper 전사와 pyannote diarization을 결합해 turns.jsonl을 생성합니다."
    )
    parser.add_argument("--input", required=True, help="회의 오디오 또는 비디오 파일 경로")
    parser.add_argument("--output", default="", help="출력 JSONL 경로")
    parser.add_argument("--output-dir", default="", help="기본 출력 폴더 (미지정 시 outputs/YYYY-MM-DD)")
    parser.add_argument("--meeting-id", default="meeting_001", help="회의 ID")
    parser.add_argument("--wav-output", default="", help="중간 WAV 파일 경로")
    parser.add_argument("--whisper-model", default="small", help="faster-whisper 모델 이름")
    parser.add_argument("--language", default="ko", help="전사 언어 코드")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--hf-token", required=True, help="Hugging Face access token")
    parser.add_argument("--max-gap", type=float, default=0.8)
    parser.add_argument("--max-duration", type=float, default=20.0)
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    if not args.output:
        output_dir = Path(args.output_dir) if args.output_dir else default_output_dir()
        args.output = str(output_dir / "turns.jsonl")
    if not args.wav_output:
        output_dir = Path(args.output_dir) if args.output_dir else default_output_dir()
        args.wav_output = str(output_dir / "meeting_16k.wav")
    build_turns(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
