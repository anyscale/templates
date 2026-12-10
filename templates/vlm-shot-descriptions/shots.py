"""Shared pieces for the three notebooks: config, the 16-frame clip, the prompt,
the training target and the eval metrics. Everything Ray lives in the notebooks."""

import base64
import json
import os
import tempfile

import cv2
import numpy as np

MODEL_ID = "Qwen/Qwen3.5-9B"  # fallback: "Qwen/Qwen3-VL-8B-Instruct"
STORAGE = "/mnt/cluster_storage/vlm-shot-descriptions"  # shared by every node
ADAPTERS = os.environ["ANYSCALE_ARTIFACT_STORAGE"] + "/vlm-shot-descriptions/adapters"
ADAPTER_NAME = "shots-lora"

# One clip = 16 frames written at 2 fps. Qwen samples video at 2 fps by default,
# so training, Ray Data LLM and Ray Serve LLM all see exactly these 16 frames.
N_FRAMES, FPS, WIDTH = 16, 2, 448

PROMPT = (
    "Describe this video shot. Return only a JSON object with these keys: "
    '"title" (short string), "activities" (list of strings), "props" (list of strings), '
    '"mood" (short string), "editing" (list of strings about cuts and camera moves).'
)
FIELDS = ["title", "activities", "props", "mood", "editing"]


def make_clip(video_path: str, start_s: float, end_s: float) -> bytes:
    """Sample 16 evenly spaced frames from [start_s, end_s] and return them as a 2 fps mp4."""
    cap = cv2.VideoCapture(video_path)
    frames = []
    for t in np.linspace(start_s, end_s, N_FRAMES, endpoint=False):
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        _, frame = cap.read()
        frames.append(cv2.resize(frame, (WIDTH, WIDTH * frame.shape[0] // frame.shape[1])))
    h, w = frames[0].shape[:2]
    with tempfile.NamedTemporaryFile(suffix=".mp4") as f:
        out = cv2.VideoWriter(f.name, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (w, h))
        for frame in frames:
            out.write(frame)
        out.release()
        return open(f.name, "rb").read()


def read_clip(clip: bytes) -> np.ndarray:
    """Decode a clip back to its 16 RGB frames, shape (16, H, W, 3)."""
    with tempfile.NamedTemporaryFile(suffix=".mp4") as f:
        f.write(clip)
        f.flush()
        cap = cv2.VideoCapture(f.name)
        frames = []
        while (frame := cap.read()[1]) is not None:
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    return np.stack(frames)


def messages(clip: bytes) -> list:
    """OpenAI-style chat messages. Ray Data LLM and Ray Serve LLM take the same format."""
    url = "data:video/mp4;base64," + base64.b64encode(clip).decode()
    return [
        {
            "role": "user",
            "content": [
                {"type": "video_url", "video_url": {"url": url}},
                {"type": "text", "text": PROMPT},
            ],
        }
    ]


def seconds(timestamp: str) -> float:
    """'00:01:02.500' -> 62.5"""
    h, m, s = timestamp.split(":")
    return int(h) * 3600 + int(m) * 60 + float(s)


def scene_target(scene: dict) -> str:
    """FineVideo scene annotation (written by Gemini) -> the JSON the model learns to write."""
    return json.dumps(
        {
            "title": scene["title"],
            "activities": [a["description"] for a in scene["activities"]],
            "props": [p["name"] for p in scene["props"]],
            "mood": scene["mood"]["description"],
            "editing": [e["description"] for e in scene["videoEditingDetails"]],
        }
    )


def rouge_l(a: str, b: str) -> float:
    """ROUGE-L F1 over lowercase words."""
    a, b = a.lower().split(), b.lower().split()
    lcs = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            lcs[i + 1][j + 1] = lcs[i][j] + 1 if x == y else max(lcs[i][j + 1], lcs[i + 1][j])
    return 2 * lcs[-1][-1] / (len(a) + len(b)) if a and b else 0.0


def score(prediction: str, target: str) -> dict:
    """JSON validity, share of the 5 fields present, ROUGE-L against the label."""
    try:
        pred = json.loads(prediction.strip().removeprefix("```json").removesuffix("```"))
    except json.JSONDecodeError:
        return {"json_valid": 0.0, "field_match": 0.0, "rouge_l": rouge_l(prediction, target)}
    return {
        "json_valid": 1.0,
        "field_match": sum(k in pred for k in FIELDS) / len(FIELDS),
        "rouge_l": rouge_l(json.dumps(pred), target),
    }
