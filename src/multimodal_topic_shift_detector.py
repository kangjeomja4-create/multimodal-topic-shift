import argparse
import json
import math
import random
from datetime import date
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import librosa
import numpy as np
import torch
import torch.nn as nn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report, f1_score
from torch.utils.data import DataLoader, Dataset


RANDOM_SEED = 7


def set_seed(seed: int = RANDOM_SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@dataclass
class TurnRecord:
    meeting_id: str
    start: float
    end: float
    speaker_id: str
    text: str
    label: Optional[int] = None

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)


def read_turns(path: Path) -> List[TurnRecord]:
    turns: List[TurnRecord] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, raw in enumerate(handle, start=1):
            raw = raw.strip()
            if not raw:
                continue
            item = json.loads(raw)
            try:
                turns.append(
                    TurnRecord(
                        meeting_id=str(item["meeting_id"]),
                        start=float(item["start"]),
                        end=float(item["end"]),
                        speaker_id=str(item["speaker_id"]),
                        text=str(item.get("text", "")),
                        label=None if "label" not in item else int(item["label"]),
                    )
                )
            except KeyError as exc:
                raise ValueError(f"missing key at line {line_no}: {exc}") from exc
    return sorted(turns, key=lambda x: (x.meeting_id, x.start, x.end))


def group_by_meeting(turns: Sequence[TurnRecord]) -> Dict[str, List[TurnRecord]]:
    grouped: Dict[str, List[TurnRecord]] = {}
    for turn in turns:
        grouped.setdefault(turn.meeting_id, []).append(turn)
    return grouped


def cosine_safe(a: np.ndarray, b: np.ndarray) -> float:
    a_norm = np.linalg.norm(a)
    b_norm = np.linalg.norm(b)
    if a_norm == 0.0 or b_norm == 0.0:
        return 0.0
    return float(np.dot(a, b) / (a_norm * b_norm))


def summarize_audio_segment(
    waveform: np.ndarray,
    sr: int,
    start_sec: float,
    end_sec: float,
) -> np.ndarray:
    start_idx = max(0, int(start_sec * sr))
    end_idx = max(start_idx + 1, int(end_sec * sr))
    segment = waveform[start_idx:end_idx]
    if len(segment) < 32:
        return np.zeros(10, dtype=np.float32)

    rms = librosa.feature.rms(y=segment)[0]
    zcr = librosa.feature.zero_crossing_rate(y=segment)[0]
    centroid = librosa.feature.spectral_centroid(y=segment, sr=sr)[0]
    bandwidth = librosa.feature.spectral_bandwidth(y=segment, sr=sr)[0]
    mfcc = librosa.feature.mfcc(y=segment, sr=sr, n_mfcc=5)

    return np.array(
        [
            float(np.mean(rms)),
            float(np.std(rms)),
            float(np.mean(zcr)),
            float(np.mean(centroid)),
            float(np.std(centroid)),
            float(np.mean(bandwidth)),
            float(np.mean(mfcc[0])),
            float(np.mean(mfcc[1])),
            float(np.mean(mfcc[2])),
            float(np.mean(mfcc[3])),
        ],
        dtype=np.float32,
    )


def summarize_video_segment(
    video_path: Path,
    start_sec: float,
    end_sec: float,
    frames_per_segment: int = 6,
) -> np.ndarray:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return np.zeros(8, dtype=np.float32)

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    total_sec = frame_count / fps if fps > 0 else 0.0
    end_sec = min(end_sec, total_sec) if total_sec else end_sec
    if end_sec <= start_sec:
        cap.release()
        return np.zeros(8, dtype=np.float32)

    sample_times = np.linspace(start_sec, end_sec, num=frames_per_segment, endpoint=False)
    brightness_values: List[float] = []
    motion_values: List[float] = []
    color_values: List[np.ndarray] = []
    prev_gray: Optional[np.ndarray] = None

    for t in sample_times:
        cap.set(cv2.CAP_PROP_POS_MSEC, float(t * 1000.0))
        ok, frame = cap.read()
        if not ok or frame is None:
            continue
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        hist = cv2.calcHist([hsv], [0, 1], None, [4, 4], [0, 180, 0, 256]).flatten()
        hist = hist / (np.sum(hist) + 1e-6)
        color_values.append(hist[:4])
        brightness_values.append(float(np.mean(gray)))
        if prev_gray is not None:
            motion_values.append(float(np.mean(cv2.absdiff(gray, prev_gray))))
        prev_gray = gray

    cap.release()
    if not brightness_values:
        return np.zeros(8, dtype=np.float32)

    color_mean = np.mean(np.vstack(color_values), axis=0) if color_values else np.zeros(4)
    return np.array(
        [
            float(np.mean(brightness_values)),
            float(np.std(brightness_values)),
            float(np.mean(motion_values)) if motion_values else 0.0,
            float(np.std(motion_values)) if motion_values else 0.0,
            float(color_mean[0]),
            float(color_mean[1]),
            float(color_mean[2]),
            float(color_mean[3]),
        ],
        dtype=np.float32,
    )


def build_interaction_features(turns: Sequence[TurnRecord], index: int) -> np.ndarray:
    current = turns[index]
    prev_turn = turns[index - 1] if index > 0 else None
    next_turn = turns[index + 1] if index + 1 < len(turns) else None

    pause_before = 0.0 if prev_turn is None else max(0.0, current.start - prev_turn.end)
    pause_after = 0.0 if next_turn is None else max(0.0, next_turn.start - current.end)
    speaker_change_before = 0.0 if prev_turn is None else float(prev_turn.speaker_id != current.speaker_id)
    speaker_change_after = 0.0 if next_turn is None else float(next_turn.speaker_id != current.speaker_id)

    window = turns[max(0, index - 5): index + 1]
    unique_speakers = len({item.speaker_id for item in window})
    same_speaker_ratio = sum(1 for item in window if item.speaker_id == current.speaker_id) / len(window)

    return np.array(
        [
            current.duration,
            math.log1p(current.duration),
            pause_before,
            pause_after,
            speaker_change_before,
            speaker_change_after,
            float(unique_speakers),
            float(same_speaker_ratio),
        ],
        dtype=np.float32,
    )


class FeatureBuilder:
    def __init__(self, max_text_features: int = 256):
        self.vectorizer = TfidfVectorizer(
            max_features=max_text_features,
            ngram_range=(1, 2),
            min_df=1,
            max_df=0.95,
        )

    def fit(self, turns: Sequence[TurnRecord]) -> None:
        self.vectorizer.fit([turn.text for turn in turns])

    def transform_text(self, turns: Sequence[TurnRecord]) -> np.ndarray:
        return self.vectorizer.transform([turn.text for turn in turns]).toarray().astype(np.float32)

    def build(
        self,
        turns: Sequence[TurnRecord],
        audio_path: Optional[Path],
        video_path: Optional[Path],
    ) -> Dict[str, np.ndarray]:
        text_features = self.transform_text(turns)
        audio_features: List[np.ndarray] = []
        visual_features: List[np.ndarray] = []
        interaction_features: List[np.ndarray] = []
        discourse_features: List[np.ndarray] = []

        waveform = None
        sr = None
        if audio_path and audio_path.exists():
            waveform, sr = librosa.load(audio_path, sr=16000)

        for index, turn in enumerate(turns):
            interaction_features.append(build_interaction_features(turns, index))

            prev_text = text_features[index - 1] if index > 0 else np.zeros_like(text_features[index])
            next_text = text_features[index + 1] if index + 1 < len(turns) else np.zeros_like(text_features[index])
            discourse_features.append(
                np.array(
                    [
                        cosine_safe(text_features[index], prev_text),
                        cosine_safe(text_features[index], next_text),
                        1.0 - cosine_safe(text_features[index], prev_text),
                        1.0 - cosine_safe(text_features[index], next_text),
                    ],
                    dtype=np.float32,
                )
            )

            if waveform is not None and sr is not None:
                audio_features.append(summarize_audio_segment(waveform, sr, turn.start, turn.end))
            else:
                audio_features.append(np.zeros(10, dtype=np.float32))

            if video_path and video_path.exists():
                visual_features.append(summarize_video_segment(video_path, turn.start, turn.end))
            else:
                visual_features.append(np.zeros(8, dtype=np.float32))

        return {
            "text": text_features,
            "audio": np.vstack(audio_features).astype(np.float32),
            "vision": np.vstack(visual_features).astype(np.float32),
            "interaction": np.vstack(interaction_features).astype(np.float32),
            "discourse": np.vstack(discourse_features).astype(np.float32),
            "labels": np.array(
                [-1 if turn.label is None else turn.label for turn in turns],
                dtype=np.int64,
            ),
        }


class TopicShiftDataset(Dataset):
    def __init__(self, features: Dict[str, np.ndarray], context_size: int = 2):
        self.features = features
        self.context_size = context_size
        self.length = len(features["text"])

    def __len__(self) -> int:
        return self.length

    def _window(self, array: np.ndarray, index: int) -> np.ndarray:
        vectors = []
        for offset in range(-self.context_size, self.context_size + 1):
            pointer = min(max(index + offset, 0), self.length - 1)
            vectors.append(array[pointer])
        return np.stack(vectors).astype(np.float32)

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        return {
            "text": torch.from_numpy(self._window(self.features["text"], index)),
            "audio": torch.from_numpy(self._window(self.features["audio"], index)),
            "vision": torch.from_numpy(self._window(self.features["vision"], index)),
            "meta": torch.from_numpy(
                self._window(
                    np.concatenate(
                        [self.features["interaction"], self.features["discourse"]],
                        axis=1,
                    ),
                    index,
                )
            ),
            "label": torch.tensor(self.features["labels"][index], dtype=torch.long),
        }


class ModalityEncoder(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.15),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MultimodalTopicShiftModel(nn.Module):
    def __init__(
        self,
        text_dim: int,
        audio_dim: int,
        vision_dim: int,
        meta_dim: int,
        hidden_dim: int = 128,
    ):
        super().__init__()
        self.text_encoder = ModalityEncoder(text_dim, hidden_dim)
        self.audio_encoder = ModalityEncoder(audio_dim, hidden_dim // 2)
        self.vision_encoder = ModalityEncoder(vision_dim, hidden_dim // 2)
        self.meta_encoder = ModalityEncoder(meta_dim, hidden_dim // 2)

        fusion_dim = hidden_dim + (hidden_dim // 2) * 3
        self.gate = nn.Sequential(
            nn.Linear(fusion_dim, fusion_dim),
            nn.Sigmoid(),
        )
        self.temporal = nn.LSTM(
            input_size=fusion_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, 2),
        )

    def forward(
        self,
        text: torch.Tensor,
        audio: torch.Tensor,
        vision: torch.Tensor,
        meta: torch.Tensor,
    ) -> torch.Tensor:
        text_repr = self.text_encoder(text)
        audio_repr = self.audio_encoder(audio)
        vision_repr = self.vision_encoder(vision)
        meta_repr = self.meta_encoder(meta)

        fused = torch.cat([text_repr, audio_repr, vision_repr, meta_repr], dim=-1)
        fused = fused * self.gate(fused)
        temporal_output, _ = self.temporal(fused)
        center_index = temporal_output.size(1) // 2
        center_state = temporal_output[:, center_index, :]
        return self.classifier(center_state)


def split_indices(n_items: int, valid_ratio: float = 0.2) -> Tuple[List[int], List[int]]:
    indices = list(range(n_items))
    random.shuffle(indices)
    valid_size = max(1, int(n_items * valid_ratio))
    return indices[valid_size:], indices[:valid_size]


def select_rows(features: Dict[str, np.ndarray], indices: Sequence[int]) -> Dict[str, np.ndarray]:
    return {key: value[list(indices)] for key, value in features.items()}


def train_model(
    train_features: Dict[str, np.ndarray],
    valid_features: Dict[str, np.ndarray],
    output_model_path: Path,
    epochs: int = 12,
    batch_size: int = 16,
    learning_rate: float = 2e-4,
) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_dataset = TopicShiftDataset(train_features)
    valid_dataset = TopicShiftDataset(valid_features)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    valid_loader = DataLoader(valid_dataset, batch_size=batch_size, shuffle=False)

    text_dim = train_features["text"].shape[1]
    audio_dim = train_features["audio"].shape[1]
    vision_dim = train_features["vision"].shape[1]
    meta_dim = train_features["interaction"].shape[1] + train_features["discourse"].shape[1]

    model = MultimodalTopicShiftModel(text_dim, audio_dim, vision_dim, meta_dim).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor([1.0, 2.5], device=device))

    best_f1 = -1.0
    best_payload = None

    for epoch in range(1, epochs + 1):
        model.train()
        for batch in train_loader:
            labels = batch["label"].to(device)
            valid_mask = labels >= 0
            if not torch.any(valid_mask):
                continue

            logits = model(
                batch["text"].to(device),
                batch["audio"].to(device),
                batch["vision"].to(device),
                batch["meta"].to(device),
            )
            loss = criterion(logits[valid_mask], labels[valid_mask])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        f1 = evaluate_model(model, valid_loader, device)["f1"]
        if f1 > best_f1:
            best_f1 = f1
            best_payload = {
                "state_dict": model.state_dict(),
                "text_dim": text_dim,
                "audio_dim": audio_dim,
                "vision_dim": vision_dim,
                "meta_dim": meta_dim,
            }
        print(f"epoch={epoch} valid_f1={f1:.4f}")

    if best_payload is None:
        raise RuntimeError("training did not produce a valid checkpoint")
    torch.save(best_payload, output_model_path)


def evaluate_model(
    model: MultimodalTopicShiftModel,
    loader: DataLoader,
    device: torch.device,
) -> Dict[str, float]:
    model.eval()
    preds: List[int] = []
    labels: List[int] = []

    with torch.no_grad():
        for batch in loader:
            batch_labels = batch["label"].cpu().numpy().tolist()
            logits = model(
                batch["text"].to(device),
                batch["audio"].to(device),
                batch["vision"].to(device),
                batch["meta"].to(device),
            )
            batch_preds = torch.argmax(logits, dim=-1).cpu().numpy().tolist()
            for pred, label in zip(batch_preds, batch_labels):
                if label >= 0:
                    preds.append(int(pred))
                    labels.append(int(label))

    if not labels:
        return {"f1": 0.0}
    return {"f1": float(f1_score(labels, preds, zero_division=0))}


def predict(
    feature_builder: FeatureBuilder,
    turns: Sequence[TurnRecord],
    feature_payload: Dict[str, np.ndarray],
    checkpoint_path: Path,
    output_path: Path,
) -> None:
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    meta_dim = feature_payload["interaction"].shape[1] + feature_payload["discourse"].shape[1]
    model = MultimodalTopicShiftModel(
        text_dim=checkpoint["text_dim"],
        audio_dim=checkpoint["audio_dim"],
        vision_dim=checkpoint["vision_dim"],
        meta_dim=meta_dim,
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    dataset = TopicShiftDataset(feature_payload)
    loader = DataLoader(dataset, batch_size=32, shuffle=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    probabilities: List[float] = []
    with torch.no_grad():
        for batch in loader:
            logits = model(
                batch["text"].to(device),
                batch["audio"].to(device),
                batch["vision"].to(device),
                batch["meta"].to(device),
            )
            probs = torch.softmax(logits, dim=-1)[:, 1].cpu().numpy().tolist()
            probabilities.extend(float(x) for x in probs)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for turn, prob in zip(turns, probabilities):
            item = {
                "meeting_id": turn.meeting_id,
                "start": turn.start,
                "end": turn.end,
                "speaker_id": turn.speaker_id,
                "text": turn.text,
                "topic_shift_probability": round(prob, 6),
                "predicted_label": int(prob >= 0.5),
            }
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")


def maybe_report(turns: Sequence[TurnRecord], prediction_path: Path) -> None:
    labels = [turn.label for turn in turns if turn.label is not None]
    if not labels:
        return

    preds = []
    gold = []
    with prediction_path.open("r", encoding="utf-8") as handle:
        for turn, raw in zip(turns, handle):
            if turn.label is None:
                continue
            pred = json.loads(raw)["predicted_label"]
            preds.append(pred)
            gold.append(turn.label)
    print(classification_report(gold, preds, digits=4, zero_division=0))


def fit_and_predict(args: argparse.Namespace) -> None:
    set_seed()
    turns = read_turns(Path(args.turns))
    builder = FeatureBuilder(max_text_features=args.max_text_features)
    builder.fit(turns)
    features = builder.build(
        turns=turns,
        audio_path=Path(args.audio) if args.audio else None,
        video_path=Path(args.video) if args.video else None,
    )

    labeled_indices = [idx for idx, value in enumerate(features["labels"]) if value >= 0]
    if args.mode == "train":
        if len(labeled_indices) < 8:
            raise ValueError("at least 8 labeled turns are recommended for training")
        train_idx, valid_idx = split_indices(len(labeled_indices), valid_ratio=args.valid_ratio)
        actual_train = [labeled_indices[i] for i in train_idx]
        actual_valid = [labeled_indices[i] for i in valid_idx]
        train_features = select_rows(features, actual_train)
        valid_features = select_rows(features, actual_valid)
        train_model(
            train_features=train_features,
            valid_features=valid_features,
            output_model_path=Path(args.model_path),
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
        )
    elif args.mode == "predict":
        predict(
            feature_builder=builder,
            turns=turns,
            feature_payload=features,
            checkpoint_path=Path(args.model_path),
            output_path=Path(args.output),
        )
        maybe_report(turns, Path(args.output))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="다화자 회의 영상에서 텍스트·음성·시각 특징을 결합해 주제 전환 구간을 예측합니다."
    )
    parser.add_argument("--mode", choices=["train", "predict"], required=True)
    parser.add_argument("--turns", required=True, help="turn 단위 JSONL 파일 경로")
    parser.add_argument("--audio", help="회의 오디오 파일 경로")
    parser.add_argument("--video", help="회의 비디오 파일 경로")
    parser.add_argument("--model-path", required=True, help="저장 또는 로드할 PyTorch 체크포인트 경로")
    parser.add_argument("--output", default="", help="예측 결과 JSONL 경로")
    parser.add_argument("--output-dir", default="", help="기본 출력 폴더 (미지정 시 outputs/YYYY-MM-DD)")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--valid-ratio", type=float, default=0.2)
    parser.add_argument("--max-text-features", type=int, default=256)
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    if args.mode == "predict" and not args.output:
        output_dir = Path(args.output_dir) if args.output_dir else Path("outputs") / date.today().isoformat()
        args.output = str(output_dir / "topic_shift_predictions.jsonl")
    fit_and_predict(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
