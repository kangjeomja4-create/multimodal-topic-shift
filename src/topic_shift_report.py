import argparse
import json
from datetime import date
from dataclasses import dataclass
from pathlib import Path
from typing import List


@dataclass
class PredictionRecord:
    meeting_id: str
    start: float
    end: float
    speaker_id: str
    text: str
    topic_shift_probability: float
    predicted_label: int


def read_predictions(path: Path) -> List[PredictionRecord]:
    records: List[PredictionRecord] = []
    with path.open("r", encoding="utf-8") as handle:
        for raw in handle:
            raw = raw.strip()
            if not raw:
                continue
            item = json.loads(raw)
            records.append(
                PredictionRecord(
                    meeting_id=str(item["meeting_id"]),
                    start=float(item["start"]),
                    end=float(item["end"]),
                    speaker_id=str(item["speaker_id"]),
                    text=str(item["text"]),
                    topic_shift_probability=float(item["topic_shift_probability"]),
                    predicted_label=int(item["predicted_label"]),
                )
            )
    return records


def format_time(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    minutes, sec = divmod(total, 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours:02d}:{minutes:02d}:{sec:02d}"
    return f"{minutes:02d}:{sec:02d}"


def filter_candidates(
    records: List[PredictionRecord],
    min_probability: float,
    top_k: int,
) -> List[PredictionRecord]:
    candidates = [record for record in records if record.topic_shift_probability >= min_probability]
    candidates.sort(key=lambda x: x.topic_shift_probability, reverse=True)
    return candidates[:top_k]


def render_markdown(records: List[PredictionRecord], candidates: List[PredictionRecord]) -> str:
    if not records:
        return "# Topic Shift Report\n\nNo prediction records found.\n"

    lines = [
        "# Topic Shift Report",
        "",
        f"- Meeting ID: `{records[0].meeting_id}`",
        f"- Total turns: {len(records)}",
        f"- Predicted topic shifts: {sum(record.predicted_label for record in records)}",
        "",
        "## Top Candidates",
        "",
    ]

    if not candidates:
        lines.append("No candidates passed the probability threshold.")
    else:
        for index, record in enumerate(candidates, start=1):
            lines.extend(
                [
                    f"### {index}. {format_time(record.start)} - {format_time(record.end)}",
                    f"- Speaker: `{record.speaker_id}`",
                    f"- Probability: `{record.topic_shift_probability:.4f}`",
                    f"- Utterance: {record.text}",
                    "",
                ]
            )

    lines.extend(["## Timeline", ""])
    for record in records:
        marker = "TOPIC_SHIFT" if record.predicted_label == 1 else "continue"
        lines.append(
            f"- [{format_time(record.start)} - {format_time(record.end)}] "
            f"{marker} | {record.speaker_id} | {record.topic_shift_probability:.4f} | {record.text}"
        )
    lines.append("")
    return "\n".join(lines)


def print_console_summary(candidates: List[PredictionRecord]) -> None:
    if not candidates:
        print("No topic-shift candidates passed the threshold.")
        return

    print("Top topic-shift candidates")
    for record in candidates:
        print(
            f"{format_time(record.start)}-{format_time(record.end)} "
            f"{record.speaker_id} prob={record.topic_shift_probability:.4f} "
            f"text={record.text}"
        )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="주제 전환 예측 JSONL을 사람이 읽기 쉬운 Markdown 리포트로 변환합니다."
    )
    parser.add_argument("--input", required=True, help="topic_shift_predictions.jsonl 경로")
    parser.add_argument("--output", default="", help="Markdown 리포트 출력 경로")
    parser.add_argument("--output-dir", default="", help="기본 출력 폴더 (미지정 시 outputs/YYYY-MM-DD)")
    parser.add_argument("--min-probability", type=float, default=0.5, help="후보로 포함할 최소 확률")
    parser.add_argument("--top-k", type=int, default=10, help="상위 후보 개수")
    args = parser.parse_args()

    if not args.output:
        output_dir = Path(args.output_dir) if args.output_dir else Path("outputs") / date.today().isoformat()
        args.output = str(output_dir / "topic_shift_report.md")

    records = read_predictions(Path(args.input))
    candidates = filter_candidates(records, min_probability=args.min_probability, top_k=args.top_k)
    markdown = render_markdown(records, candidates)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(markdown, encoding="utf-8")
    print_console_summary(candidates)
    print(f"saved={args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
