import importlib
import subprocess
import sys
from pathlib import Path


COMMANDS = {
    "meeting_turn_builder": "meeting_turn_builder",
    "topic_shift_detector": "multimodal_topic_shift_detector",
    "topic_shift_report": "topic_shift_report",
    "topic_shift_app": "topic_shift_app",
    "youtube_blog_generator": "youtube_blog_generator",
    "output_index": "output_index",
}


def print_help() -> None:
    print("Usage: python -m src <command> [args]")
    print("Commands:")
    for key in COMMANDS:
        print(f"  {key}")


def main() -> int:
    if len(sys.argv) < 2 or sys.argv[1] in {"-h", "--help"}:
        print_help()
        return 0

    command = sys.argv[1]
    if command not in COMMANDS:
        print(f"Unknown command: {command}")
        print_help()
        return 1

    module_name = COMMANDS[command]
    module_path = Path(__file__).resolve().parent / f"{module_name}.py"

    if command == "topic_shift_app":
        return subprocess.run(
            [sys.executable, "-m", "streamlit", "run", str(module_path)],
            check=False,
        ).returncode

    module = importlib.import_module(f"src.{module_name}")
    if hasattr(module, "main"):
        return int(module.main())

    print(f"{module_name} does not expose main().")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
