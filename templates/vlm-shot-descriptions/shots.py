"""Shared pieces for the three notebooks: config, the 16-frame clip, the prompt,
the training target and the eval metrics. Everything Ray lives in the notebooks."""

import base64
import json
import os
import tempfile

import av
import cv2
import numpy as np

MODEL_ID = "Qwen/Qwen3-VL-8B-Instruct"  # Qwen/Qwen3.5-9B also works: add flash-linear-attention to train it on a 48 GB GPU (RESULTS.md)
STORAGE = "/mnt/cluster_storage/vlm-shot-descriptions"  # shared by every node
ADAPTERS = os.environ["ANYSCALE_ARTIFACT_STORAGE"] + "/vlm-shot-descriptions/adapters"
ADAPTER_NAME = "shots-lora"

# One clip = 16 frames written at 2 fps. Qwen samples video at 2 fps by default,
# so training, Ray Data LLM and Ray Serve LLM all see exactly these 16 frames.
N_FRAMES, FPS, SIDE = 16, 2, 448  # SIDE: longest side of a frame, in pixels

PROMPT = (
    "Describe this video shot. Return only a JSON object with these keys: "
    '"title" (short string), "activities" (list of strings), "props" (list of strings), '
    '"mood" (short string), "editing" (list of strings about cuts and camera moves).'
)
FIELDS = ["title", "activities", "props", "mood", "editing"]

# Same sampling for batch (Ray Data LLM) and online (Ray Serve LLM), so the same clip gets the same answer.
SAMPLING = {"temperature": 0, "max_tokens": 512, "repetition_penalty": 1.05}


def frames_at(video_path: str, times) -> list:
    """RGB frames at the given times (seconds), with the longest side resized to SIDE."""
    cap = cv2.VideoCapture(video_path)
    last = cap.get(cv2.CAP_PROP_FRAME_COUNT) / cap.get(cv2.CAP_PROP_FPS) - 1  # some annotations run past the last frame
    frames = []
    for t in np.minimum(times, last):
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        frame = cap.read()[1]
        h, w = frame.shape[:2]
        scale = SIDE / max(h, w)  # same token budget for landscape and portrait video
        frame = cv2.resize(frame, (round(w * scale) // 2 * 2, round(h * scale) // 2 * 2))  # H.264 needs even sizes
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    return frames


def h264(frames: list, fps: int) -> bytes:
    """RGB frames -> H.264 mp4 bytes. Plays in the browser; vLLM and OpenCV decode it too."""
    with tempfile.NamedTemporaryFile(suffix=".mp4") as f:
        with av.open(f.name, "w") as out:
            stream = out.add_stream("libx264", rate=fps)
            stream.height, stream.width = frames[0].shape[:2]
            for frame in frames:
                out.mux(stream.encode(av.VideoFrame.from_ndarray(frame, format="rgb24")))
            out.mux(stream.encode())
        return open(f.name, "rb").read()


def make_clip(video_path: str, start_s: float, end_s: float) -> bytes:
    """The model input: 16 evenly spaced frames from [start_s, end_s], as a 2 fps H.264 clip."""
    return h264(frames_at(video_path, np.linspace(start_s, end_s, N_FRAMES, endpoint=False)), FPS)


def preview(video_path: str, start_s: float, end_s: float) -> bytes:
    """The real scene for people to watch: up to 12 s at 12 fps."""
    return h264(frames_at(video_path, np.arange(start_s, min(end_s, start_s + 12), 1 / 12)), 12)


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


def contact_sheet(clip: bytes):
    """The 16 frames as one 4x4 image, for display."""
    from PIL import Image

    frames = read_clip(clip)
    rows = [np.concatenate(frames[i : i + 4], axis=1) for i in range(0, N_FRAMES, 4)]
    return Image.fromarray(np.concatenate(rows)).reduce(2)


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
    return 2 * lcs[-1][-1] / (len(a) + len(b)) if a or b else 1.0  # two empty answers match


def parse(answer: str) -> dict:
    """A model answer as a dict; Qwen3.5 wraps JSON in ```json fences. {} if it is not valid JSON."""
    try:
        return json.loads(answer.strip().removeprefix("```json").removesuffix("```"))
    except json.JSONDecodeError:
        return {}


def score(prediction: str, target: str) -> dict:
    """JSON validity, ROUGE-L per field against the label, and how many list items the answer has."""
    pred, target = parse(prediction), parse(target)
    text = lambda value: " ".join(map(str, value)) if isinstance(value, list) else str(value)
    return {
        "json_valid": float(bool(pred)),
        **{field: rouge_l(text(pred.get(field, "")), text(target.get(field, ""))) for field in FIELDS},
        "list_items": sum(len(pred.get(field, [])) for field in ("activities", "props", "editing")),
    }
