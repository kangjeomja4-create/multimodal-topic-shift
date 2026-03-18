import argparse
import tempfile
from pathlib import Path

import streamlit as st

try:
    from src.meeting_turn_builder import build_turns
    from src.multimodal_topic_shift_detector import fit_and_predict
    from src.topic_shift_report import filter_candidates, read_predictions, render_markdown
except ModuleNotFoundError:
    from meeting_turn_builder import build_turns
    from multimodal_topic_shift_detector import fit_and_predict
    from topic_shift_report import filter_candidates, read_predictions, render_markdown


def save_uploaded_file(uploaded_file, target_path: Path) -> Path:
    target_path.write_bytes(uploaded_file.getbuffer())
    return target_path


def build_turns_from_ui(
    media_path: Path,
    workdir: Path,
    whisper_model: str,
    language: str,
    device: str,
    hf_token: str,
    meeting_id: str,
) -> Path:
    turns_path = workdir / "turns.jsonl"
    wav_path = workdir / "meeting_16k.wav"
    args = argparse.Namespace(
        input=str(media_path),
        output=str(turns_path),
        meeting_id=meeting_id,
        wav_output=str(wav_path),
        whisper_model=whisper_model,
        language=language,
        device=device,
        hf_token=hf_token,
        max_gap=0.8,
        max_duration=20.0,
    )
    build_turns(args)
    return turns_path


def predict_from_ui(
    turns_path: Path,
    audio_path: Path,
    video_path: Path,
    model_path: Path,
    output_path: Path,
) -> Path:
    args = argparse.Namespace(
        mode="predict",
        turns=str(turns_path),
        audio=str(audio_path),
        video=str(video_path),
        model_path=str(model_path),
        output=str(output_path),
        epochs=12,
        batch_size=16,
        learning_rate=2e-4,
        valid_ratio=0.2,
        max_text_features=256,
    )
    fit_and_predict(args)
    return output_path


def render_report(prediction_path: Path, min_probability: float, top_k: int) -> str:
    records = read_predictions(prediction_path)
    candidates = filter_candidates(records, min_probability=min_probability, top_k=top_k)
    return render_markdown(records, candidates)


def main() -> None:
    st.set_page_config(page_title="Topic Shift Detector", page_icon="TS", layout="wide")
    st.title("Multimodal Topic Shift Detector")
    st.caption("회의 영상에서 화자별 발화를 만들고, 주제 전환 후보를 리포트로 확인합니다.")

    with st.sidebar:
        st.header("Settings")
        meeting_id = st.text_input("Meeting ID", value="meeting_demo")
        whisper_model = st.selectbox("Whisper model", ["tiny", "base", "small", "medium"], index=2)
        language = st.text_input("Language", value="ko")
        device = st.selectbox("Device", ["cpu", "cuda"], index=0)
        min_probability = st.slider("Min probability", min_value=0.1, max_value=0.95, value=0.6, step=0.05)
        top_k = st.slider("Top K", min_value=3, max_value=20, value=10, step=1)

    st.subheader("Inputs")
    media_file = st.file_uploader(
        "회의 비디오 또는 오디오 업로드", type=["mp4", "mov", "mkv", "mp3", "wav", "m4a"]
    )
    model_file = st.file_uploader("학습된 topic shift 모델 업로드 (.pt)", type=["pt"])
    hf_token = st.text_input("Hugging Face token", type="password")

    if st.button("Run Pipeline", type="primary", use_container_width=True):
        if media_file is None:
            st.error("회의 파일을 먼저 업로드해 주세요.")
            return
        if model_file is None:
            st.error("학습된 모델 파일(.pt)이 필요합니다.")
            return
        if not hf_token:
            st.error("pyannote diarization을 위해 Hugging Face token이 필요합니다.")
            return

        with tempfile.TemporaryDirectory() as temp_dir:
            workdir = Path(temp_dir)
            media_path = save_uploaded_file(media_file, workdir / media_file.name)
            model_path = save_uploaded_file(model_file, workdir / model_file.name)
            turns_path = workdir / "turns.jsonl"
            prediction_path = workdir / "topic_shift_predictions.jsonl"

            try:
                with st.status("Processing meeting media...", expanded=True) as status:
                    st.write("1/3 화자별 발화 turn 생성")
                    turns_path = build_turns_from_ui(
                        media_path=media_path,
                        workdir=workdir,
                        whisper_model=whisper_model,
                        language=language,
                        device=device,
                        hf_token=hf_token,
                        meeting_id=meeting_id,
                    )

                    st.write("2/3 주제 전환 예측")
                    predict_from_ui(
                        turns_path=turns_path,
                        audio_path=workdir / "meeting_16k.wav",
                        video_path=media_path,
                        model_path=model_path,
                        output_path=prediction_path,
                    )

                    st.write("3/3 리포트 생성")
                    report_markdown = render_report(
                        prediction_path=prediction_path,
                        min_probability=min_probability,
                        top_k=top_k,
                    )
                    status.update(label="Completed", state="complete", expanded=False)
            except Exception as exc:
                st.exception(exc)
                return

            col1, col2 = st.columns([1, 1])
            with col1:
                st.subheader("Turns JSONL")
                turns_text = turns_path.read_text(encoding="utf-8")
                st.code(turns_text[:12000], language="json")
                st.download_button(
                    label="Download turns.jsonl",
                    data=turns_text,
                    file_name="turns.jsonl",
                    mime="application/json",
                    use_container_width=True,
                )

            with col2:
                st.subheader("Report")
                st.markdown(report_markdown)
                st.download_button(
                    label="Download report.md",
                    data=report_markdown,
                    file_name="topic_shift_report.md",
                    mime="text/markdown",
                    use_container_width=True,
                )

            st.subheader("Predictions JSONL")
            prediction_text = prediction_path.read_text(encoding="utf-8")
            st.code(prediction_text[:12000], language="json")
            st.download_button(
                label="Download predictions.jsonl",
                data=prediction_text,
                file_name="topic_shift_predictions.jsonl",
                mime="application/json",
                use_container_width=True,
            )


if __name__ == "__main__":
    main()
