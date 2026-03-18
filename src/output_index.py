from __future__ import annotations

from datetime import datetime
from pathlib import Path


def summarize_outputs(outputs_dir: Path) -> str:
    lines = [
        "# Outputs Index",
        "",
        f"Updated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
    ]

    if not outputs_dir.exists():
        lines.append("No outputs folder found.")
        lines.append("")
        return "\n".join(lines)

    date_dirs = sorted(
        [item for item in outputs_dir.iterdir() if item.is_dir()],
        key=lambda p: p.name,
        reverse=True,
    )
    if not date_dirs:
        lines.append("No dated output folders found.")
        lines.append("")
        return "\n".join(lines)

    for date_dir in date_dirs:
        lines.append(f"## {date_dir.name}")
        files = sorted([item for item in date_dir.iterdir() if item.is_file()])
        if not files:
            lines.append("- (empty)")
            lines.append("")
            continue
        for file_path in files:
            size_kb = max(1, file_path.stat().st_size // 1024)
            lines.append(f"- {file_path.name} ({size_kb} KB)")
        lines.append("")

    return "\n".join(lines)


def main() -> int:
    outputs_dir = Path("outputs")
    index_path = outputs_dir / "index.md"
    outputs_dir.mkdir(parents=True, exist_ok=True)
    index_path.write_text(summarize_outputs(outputs_dir), encoding="utf-8")
    print(f"saved={index_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
