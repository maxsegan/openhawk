"""Default-off secondary event proposals from a whole-frame spotter, unioned into the emissions.

The primary event stream is the crop detector's ``event_emissions.json`` (``event_video_model``).
With ``--event-spotter-union`` the ``event_inference`` stage runs two more commands after it:

``infer``
    The public E2E-Spot tennis checkpoint ``tennis_rny008gsm_gru_rgb`` (BSD-3, authors' network
    code, no training here) scores every extracted point clip of the match on whole frames. Each
    clip is decoded from the processing video over [first, last] native PTS +- 3 s with the
    pinned ffmpeg (``-copyts`` + ``showinfo``: every fed frame carries its exact stream PTS);
    50/60 fps sources feed every second decoded frame. Preprocessing is the authors' eval path
    (bilinear 398x224, JPEG q95, centre crop 224, ImageNet norm, 100-frame clips with 50
    overlap). Writes ``event_spotter_v1/<clip>.npz`` and ``event_spotter_v1/manifest.json`` with
    the model identity (checkpoint, config and every imported network source file by sha256,
    verified against the pin before import) and the measured cost.

``union``
    The frozen rule of event-architecture-20261026 arm A (``spot_union``; selected on the L2
    development windows, not tuned on flights): one secondary row per spotter peak (local max
    over +-1 fed frame; far/near swing+serve -> contact, bounce -> bounce) with score >= 0.65,
    at an exact native frame of the clip, with no same-type row within 100 ms that S6's own
    release chain (``upstream_gate_release`` around the shared operating-point restatement, the
    pipeline component policy) accepts. A secondary row copies the nearest same-clip primary
    row of its type (else any type), overwrites every time and verdict field (marginals 0.995),
    and takes its location from the crop detector's own prediction at that frame when one
    exists (crop centre + xy head, court fractions and transport from the crop manifest), else
    from the S4 track (court transport marked unreliable), else the copied location (marked).
    Every secondary row carries ``secondary_event_source`` provenance, which S6 reads
    (``auto_packet.SECONDARY_PROVENANCE_KEYS``: same-type merge, secondary ground guard).
    Primary rows are kept verbatim and in order. The primary file is kept beside the union as
    ``event_emissions.primary.json`` and the emission manifest gains a ``secondary_event_union``
    block binding both.

Rollback: leave the switch off. The stage command, inputs and outputs are then exactly the
primary ones, so the emissions are byte-identical (``test_event_spotter_union``).

Run by ``broadcast_runner``; by hand (``-I``: the network code is fetched, hash-pinned)::

    python -I cv/pipeline/event_spotter_union.py infer --root UPSTREAM --match-id M --video V
    python -I cv/pipeline/event_spotter_union.py union --root UPSTREAM --match-id M
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:  # -I drops the cwd; the repo root is the import root
    sys.path.insert(0, str(REPO))

import argparse  # noqa: E402
import copy  # noqa: E402
import csv  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import resource  # noqa: E402
import subprocess  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
import types  # noqa: E402
from collections import Counter, defaultdict  # noqa: E402
from fractions import Fraction  # noqa: E402

import numpy as np  # noqa: E402

from cv.pipeline import provenance  # noqa: E402
from cv.pipeline.paths import data_root  # noqa: E402
from cv.pipeline.resolution import native_point_reader  # noqa: E402

SCORES_SCHEMA = "event_spotter_scores_v1"
UNION_SCHEMA = "event_spotter_union_v1"
SOURCE = "e2e_spot_tennis_rny008gsm_gru_rgb"
PROVENANCE_KEY = "secondary_event_source"  # auto_packet.SECONDARY_PROVENANCE_KEYS
SCORES_DIR = "event_spotter_v1"
PRIMARY_SUFFIX = ".primary.json"
UNION_RECORD = "event_spotter_union_v1.json"
FRAMES_DIR = "audit_frames_native_1080"

PIN_DIR = data_root() / "models/pipeline/e2e_spot_rny008"
#: Every file the spotter loads, by sha256 (checkpoint, config, the authors' network code at
#: https://github.com/jhong93/spot commit edec4201471beed631bed374bd0b95fcdc8a2f4f, BSD-3).
PIN = {
    "checkpoint_041.pt": "297cf7c4d68f7f89d0467c836fc594d0be40f08fc72669a37434cc31213782ac",
    "config.json": "b8861590cf148616797f519df8866a28ee91c6f2a523fda308a65211c61517ad",
    "spot/LICENSE": "479cb5067a0624756fdb3e0373117dcae380e3dab5810ddf79ee7b2cd03f83dd",
    "spot/model/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "spot/model/common.py": "0e8587e717672b057cbeef5ea4da52f1dfba73a49e02dbcfcd001454dc2a7609",
    "spot/model/feature.py": "0d1876315531a9efd906a97d573e661b0fd57e16aa9bff8a646b21fe3c4f391f",
    "spot/model/modules.py": "3af7722d18c23cd2494d0b0d2c98e02a333b09fb33db5eb7537c51559fec349d",
    "spot/model/shift.py": "26f351871f462035fbc76f6f416fb192c80a1451c3d4e03b3a9717a65428f566",
    "spot/model/impl/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "spot/model/impl/asformer.py": "9c08cc47e118e3eea7ff936f7c52cfa7fe08085d38906b917a9af5124f8dd61a",
    "spot/model/impl/calf.py": "2ff041b617f81061a109666744a8ca01452cd9cab35459c1acd333228022f8d6",
    "spot/model/impl/gsm.py": "018e95c9bce38dbffab3025b8c464d925b8fb34dfd470c98ea45404ca088d532",
    "spot/model/impl/gtad.py": "f03f8342b3eb0671e103d146c8cb572e4c8f9af29e4baed7c20e361004f8986f",
    "spot/model/impl/tsm.py": "6974870d05491183d822694820ef1f7999766ed5d3fdf74e81158db317a5e79b",
}
SPOT_COMMIT = "edec4201471beed631bed374bd0b95fcdc8a2f4f"
FFMPEG = data_root() / "tools/ffmpeg-8.0.1_4-d959337b/bin/ffmpeg"
FFPROBE = data_root() / "tools/ffmpeg-8.0.1_4-d959337b/bin/ffprobe"

# Model and preprocessing (public_spotting_baselines.spot_model, unchanged).
CLASSES = (
    "far_court_bounce",
    "far_court_swing",
    "far_court_serve",
    "near_court_bounce",
    "near_court_swing",
    "near_court_serve",
)
THEIRS_TO_OURS = {"contact": ("serve", "swing"), "bounce": ("bounce",)}
IMAGENET_MEAN = np.asarray([0.485, 0.456, 0.406], np.float32)
IMAGENET_STD = np.asarray([0.229, 0.224, 0.225], np.float32)
FRAME_H, CROP, CLIP_LEN, PAD_LEN = 224, 224, 100, 5
PAD_S = 3.0
HALF_CADENCE_ABOVE_FPS = 40.0
SHOWINFO = re.compile(r"Parsed_showinfo.*?\bn:\s*(\d+)\s+pts:\s*(-?\d+)\s+pts_time:\s*(\S+)")

# Frozen union rule (event_architecture.arm_a_downstream).
THRESHOLD = 0.65
GAP_S = 0.100
SYNTH_MARGINAL = 0.995
TYPES = ("contact", "bounce")
DECODER_CLASSES = ("none", "contact", "bounce", "net_hit")  # event_grammar_decoder.CLASSES
CROP_HALF_WIDTH, CROP_HALF_HEIGHT = 96.0, 54.0  # event_grammar_decoder
DROP_KEYS = {
    "terminal_support",
    "terminal_evidence",
    "court_exit_after",
    "track_exit_after",
    "terminal_kind",
    "event_identity_support",
    "pre_impulse_tracking_arc_gate",
    "point_end",
    "time_neighborhood",
    "s6_event_operating_point_restatement",
}
RULE = {
    "source": SOURCE,
    "score_threshold": THRESHOLD,
    "same_type_exclusion_s": GAP_S,
    "exclusion_against": "rows S6's release chain accepts (pipeline component policy)",
    "peaks": "local maximum over +-1 fed frame, exact native clip frame by PTS",
    "class_map": {k: list(v) for k, v in THEIRS_TO_OURS.items()},
    "synthesized_marginal": SYNTH_MARGINAL,
    "origin": "event-architecture-20261026 arm A spot_union (frozen; L2 development)",
}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _read(path: Path):
    return json.loads(Path(path).read_text())


def _write(path: Path, value, **kwargs) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, **kwargs) + "\n")
    tmp.replace(path)


# ------------------------------------------------------------------------------- model


def verify_pin(pin_dir: Path = PIN_DIR) -> list[dict]:
    """sha256 of every pinned file; refuse to load anything that differs."""
    records = []
    for name, digest in PIN.items():
        path = pin_dir / name
        actual = _sha256(path) if path.is_file() else None
        if actual != digest:
            raise ValueError(f"spotter pin {path} is {actual}, expected {digest}")
        records.append(provenance.file_record(path, role="event_spotter_model"))
    return records


def model_identity(pin_dir: Path = PIN_DIR) -> dict:
    return {
        "name": SOURCE,
        "source": "https://github.com/jhong93/spot (BSD-3), published tennis checkpoint",
        "spot_commit": SPOT_COMMIT,
        "files": verify_pin(pin_dir),
    }


def _import_spot(pin_dir: Path) -> None:
    if "tabulate" not in sys.modules:  # only their printing code uses it
        import importlib.machinery

        try:
            import tabulate  # noqa: F401
        except ModuleNotFoundError:
            stub = types.ModuleType("tabulate")
            stub.__spec__ = importlib.machinery.ModuleSpec("tabulate", None)
            stub.tabulate = lambda rows, **_: "\n".join(str(r) for r in rows)
            sys.modules["tabulate"] = stub
    # Their shift.py names the 2022 timm path; timm 1.0 moved ConvBnAct to timm.layers.
    import timm
    import timm.layers.conv_bn_act as conv_bn_act

    if not hasattr(timm.models, "layers") or not hasattr(timm.models.layers, "conv_bn_act"):
        shim = types.ModuleType("timm.models.layers")
        shim.conv_bn_act = conv_bn_act
        timm.models.layers = shim
    if not hasattr(conv_bn_act, "ConvBnAct"):
        conv_bn_act.ConvBnAct = conv_bn_act.ConvNormAct
    if str(pin_dir / "spot") not in sys.path:
        sys.path.insert(0, str(pin_dir / "spot"))


def load_model(device: str, pin_dir: Path = PIN_DIR):
    """The authors' rny008_gsm + GRU layer stack (``train_e2e.E2EModel.Impl``), strict load."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    verify_pin(pin_dir)
    _import_spot(pin_dir)
    import timm
    from model.modules import GRUPrediction
    from model.shift import make_temporal_shift

    config = _read(pin_dir / "config.json")
    assert config["modality"] == "rgb" and config["temporal_arch"] == "gru", config
    assert config["feature_arch"] == "rny008_gsm", config

    class Impl(nn.Module):
        def __init__(self, num_classes: int, clip_len: int):
            super().__init__()
            features = timm.create_model("regnety_008", pretrained=False)
            feat_dim = features.head.fc.in_features
            features.head.fc = nn.Identity()
            make_temporal_shift(features, clip_len, is_gsm=True)
            self._require_clip_len = clip_len
            self._features = features
            self._feat_dim = feat_dim
            self._pred_fine = GRUPrediction(feat_dim, num_classes, min(feat_dim, 768), num_layers=1)

        def forward(self, x):
            batch, true_len, c, h, w = x.shape
            clip_len = true_len
            if true_len < self._require_clip_len:
                x = F.pad(x, (0,) * 7 + (self._require_clip_len - true_len,))
                clip_len = self._require_clip_len
            feat = self._features(x.view(-1, c, h, w)).reshape(batch, clip_len, self._feat_dim)
            return self._pred_fine(feat[:, :true_len, :])

    model = Impl(config["num_classes"] + 1, config["clip_len"])
    state = torch.load(pin_dir / "checkpoint_041.pt", map_location="cpu")
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


def their_frame(bgr_1080: np.ndarray) -> np.ndarray:
    """One native frame -> the 398x224 RGB picture their loader reads (bilinear, JPEG q95)."""
    import cv2

    h, w = bgr_1080.shape[:2]
    small = cv2.resize(bgr_1080, (int(w / h * FRAME_H), FRAME_H)) if h != FRAME_H else bgr_1080
    ok, buf = cv2.imencode(".jpg", small)
    assert ok
    return cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def to_tensor(frames_rgb: np.ndarray):
    import torch

    left = int(round((frames_rgb.shape[2] - CROP) / 2.0))  # torchvision CenterCrop
    crop = frames_rgb[:, :, left : left + CROP, :].astype(np.float32) / 255.0
    crop = (crop - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(np.ascontiguousarray(crop.transpose(0, 3, 1, 2)))


def score_frames(model, frames, device: str) -> np.ndarray:
    """Per-frame softmax (T, 7) averaged over 100-frame clips with 50 overlap (their eval)."""
    import torch

    total, overlap = frames.shape[0], CLIP_LEN // 2
    scores = np.zeros((total, len(CLASSES) + 1), np.float32)
    support = np.zeros(total, np.int32)
    with torch.no_grad():
        for start in range(-PAD_LEN, max(1, total - overlap), CLIP_LEN - overlap):
            clip = torch.zeros((CLIP_LEN, *frames.shape[1:]), dtype=frames.dtype)
            lo, hi = max(start, 0), min(start + CLIP_LEN, total)
            clip[lo - start : hi - start] = frames[lo:hi]
            with torch.autocast("cuda", enabled=device.startswith("cuda")):
                pred = model(clip.unsqueeze(0).to(device))
            prob = torch.softmax(pred.float(), dim=2)[0].cpu().numpy()
            scores[lo:hi] += prob[lo - start : hi - start]
            support[lo:hi] += 1
    assert support.min() > 0
    return scores / support[:, None]


# ------------------------------------------------------------------------------- decode


def time_base(video: Path) -> Fraction:
    out = subprocess.run(
        [str(FFPROBE), "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=time_base", "-of", "csv=p=0", str(video)],
        capture_output=True, text=True, check=True,
    ).stdout.strip()  # fmt: skip
    return Fraction(out)


def decode_fed(video: Path, start: float, end: float, fps: float, half: bool, threads: int = 2):
    """[(pts, seconds, their_frame)] for fed native frames with start <= t <= end.

    Half cadence keeps even decoded indices counted from the seek point. Returns the frames,
    the ffmpeg child CPU seconds, the decoded count and the stream time base.
    """
    tb = time_base(video)
    seek = max(0.0, start - 0.5)
    count = int(np.ceil((end - seek) * fps)) + 8
    cmd = [
        str(FFMPEG), "-nostdin", "-hide_banner", "-loglevel", "info", "-threads", str(threads),
        "-copyts", "-ss", f"{seek:.6f}", "-i", str(video), "-frames:v", str(count),
        "-vf", "showinfo", "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "bgr24", "-",
    ]  # fmt: skip
    before = resource.getrusage(resource.RUSAGE_CHILDREN)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    log: list[str] = []
    reader = threading.Thread(target=lambda: log.extend(proc.stderr.read().decode().splitlines()))
    reader.start()
    size = 1920 * 1080 * 3
    pictures, index = [], 0
    while True:
        buf = proc.stdout.read(size)
        if len(buf) < size:
            break
        keep = not half or index % 2 == 0
        index += 1
        pictures.append(their_frame(np.frombuffer(buf, np.uint8).reshape(1080, 1920, 3)) if keep else None)  # fmt: skip
    proc.stdout.close()
    proc.wait()
    reader.join()
    after = resource.getrusage(resource.RUSAGE_CHILDREN)
    cpu = (after.ru_utime - before.ru_utime) + (after.ru_stime - before.ru_stime)
    stamps = [
        (int(m.group(1)), int(m.group(2)), float(m.group(3)))
        for m in map(SHOWINFO.search, log)
        if m
    ]
    # -frames:v stops the encoder; showinfo may already have logged a few more frames.
    if proc.returncode != 0 or not 0 <= len(stamps) - len(pictures) <= 4 or not pictures:
        raise RuntimeError(f"{video}: rc {proc.returncode}, {len(stamps)} stamps, {len(pictures)} frames")  # fmt: skip
    if [n for n, _, _ in stamps[: len(pictures)]] != list(range(len(pictures))):
        raise RuntimeError(f"{video}: showinfo order")
    out = []
    for (_, pts, pts_time), picture in zip(stamps, pictures):
        seconds = float(pts * tb)
        if abs(seconds - pts_time) >= 1e-3:
            raise RuntimeError(f"{video}: PTS {pts} disagrees with showinfo {pts_time}")
        if start - 1e-6 <= seconds <= end + 1e-6:
            out.append((pts, seconds, picture))
    if [p for p, _, _ in out] != sorted(p for p, _, _ in out):
        raise RuntimeError(f"{video}: non-monotone PTS")
    # Padding before the source's first frame does not exist: when the seek was clamped to the
    # start of the file, the first decoded frame is the earliest picture available.
    floor = start if seek > 0 else max(start, float(stamps[0][1] * tb))
    if not out or out[0][1] > floor + 1.5 / fps:
        raise RuntimeError(f"{video}: no decoded frame at the clip start {start}")
    return [f for f in out if f[2] is not None], cpu, len(pictures), str(tb)


def clip_clocks(match_dir: Path) -> dict[str, dict]:
    """Every extracted clip's native clock (``player_frame_extraction_v1`` receipt)."""
    clips = {}
    for d in sorted((match_dir / FRAMES_DIR).glob("pt*")):
        receipt_path = d / "extraction_receipt.json"
        if not receipt_path.is_file():
            continue
        clock = _read(receipt_path)["native_clock"]
        names = [f["name"] for f in clock["frames"]]
        if names != [f"f_{i:04d}.jpg" for i in range(1, len(names) + 1)]:
            raise ValueError(f"{d}: native clock does not name f_0001.. in order")
        clips[d.name] = {
            "clip_key": f"{match_dir.name}__{d.name}",
            "time_base": clock["time_base"],
            "source_pts": [int(f["source_pts"]) for f in clock["frames"]],
            "receipt": provenance.file_record(receipt_path, role="native_extraction_receipt"),
        }
    return clips


def clip_seconds(clip: dict) -> list[float]:
    tb = Fraction(clip["time_base"])
    return [float(p * tb) for p in clip["source_pts"]]


def infer_cmd(args) -> None:
    import torch

    match_dir = args.root / args.match_id
    out = args.root / SCORES_DIR
    fps = float(args.fps)
    identity = model_identity()
    model = load_model(args.device)
    clips = clip_clocks(match_dir)
    cost: dict[str, float] = defaultdict(float)
    records = {}
    for name, clip in clips.items():
        target = out / f"{name}.npz"
        secs = clip_seconds(clip)
        t0 = time.time()
        frames, ff_cpu, decoded, tb = decode_fed(
            args.video, secs[0] - PAD_S, secs[-1] + PAD_S, fps, fps > HALF_CADENCE_ABOVE_FPS
        )
        if Fraction(tb) != Fraction(clip["time_base"]):
            raise ValueError(f"{name}: video time base {tb} differs from the clip clock")
        t1 = time.time()
        if args.device.startswith("cuda"):
            torch.cuda.synchronize()
        scores = score_frames(model, to_tensor(np.stack([f[2] for f in frames])), args.device)
        if args.device.startswith("cuda"):
            torch.cuda.synchronize()
        t2 = time.time()
        target.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            target,
            scores=scores.astype(np.float32),
            pts=np.asarray([f[0] for f in frames], np.int64),
            seconds=np.asarray([f[1] for f in frames], np.float64),
            time_base=np.asarray(tb),
        )
        records[name] = {
            "fed_frames": len(frames),
            "receipt": clip["receipt"],
            **provenance.file_record(target, role="event_spotter_scores"),
        }
        cost["clips"] += 1
        cost["native_frames_decoded"] += decoded
        cost["fed_frames"] += len(frames)
        cost["ffmpeg_cpu_s"] += ff_cpu
        cost["decode_wall_s"] += t1 - t0
        cost["gpu_wall_s"] += t2 - t1
        print(f"spotter {name} fed {len(frames)} dec {t1 - t0:.1f}s gpu {t2 - t1:.1f}s", flush=True)
    _write(
        out / "manifest.json",
        {
            "schema": SCORES_SCHEMA,
            "provenance": provenance.build_provenance(
                root=REPO,
                mode=provenance.AUTOMATIC_MODE,
                source_videos=[provenance.file_record(args.video, role="processing_video")],
                models=[identity],
                configuration={
                    "classes": list(CLASSES),
                    "preprocessing": "bilinear 398x224, JPEG q95, centre crop 224, ImageNet norm",
                    "clip_len": CLIP_LEN,
                    "overlap": CLIP_LEN // 2,
                    "pad_s": PAD_S,
                    "cadence": f"every second decoded frame above {HALF_CADENCE_ABOVE_FPS:g} fps",
                    "decoder": "ffmpeg -copyts showinfo, exact stream PTS",
                    "fps": fps,
                    "device": args.device,
                    "torch": torch.__version__,
                },
            ),
            "clips": records,
            "cost": dict(cost),
        },
        indent=1,
        sort_keys=True,
    )


# ------------------------------------------------------------------------------- union


def peaks(z, lo: float, hi: float) -> list[dict]:
    """Local maxima (>= both neighbours, >= 1e-4) per merged class inside [lo, hi] seconds."""
    seconds = z["seconds"]
    out = []
    for event_type, suffixes in THEIRS_TO_OURS.items():
        columns = [i + 1 for i, name in enumerate(CLASSES) if name.endswith(suffixes)]
        series = z["scores"][:, columns].sum(axis=1)
        for i, s in enumerate(series):
            left = series[i - 1] if i > 0 else -1.0
            right = series[i + 1] if i + 1 < len(series) else -1.0
            if s < 1e-4 or s < left or s < right:
                continue
            if lo <= seconds[i] <= hi:
                out.append({"event_type": event_type, "t": float(seconds[i]), "score": float(s)})
    return out


def clip_peaks(root: Path, match_id: str, scores: Path | None = None) -> list[dict]:
    """Spotter peaks of every clip at their exact native clip frame (by PTS)."""
    rows = []
    for name, clip in clip_clocks(root / match_id).items():
        z = np.load((scores or root / SCORES_DIR) / f"{name}.npz")
        if Fraction(str(z["time_base"])) != Fraction(clip["time_base"]):
            raise ValueError(f"{name}: spotter scores time base differs from the clip clock")
        sec_to_pts = {float(s): int(p) for s, p in zip(z["seconds"], z["pts"])}
        frame_of = {p: i + 1 for i, p in enumerate(clip["source_pts"])}
        secs = clip_seconds(clip)
        for p in peaks(z, secs[0], secs[-1]):
            pts = sec_to_pts[p["t"]]
            if pts not in frame_of:
                continue
            rows.append(
                {
                    "clip_key": clip["clip_key"],
                    "frame": frame_of[pts],
                    "pts": pts,
                    "seconds": p["t"],
                    "event_type": p["event_type"],
                    "score": p["score"],
                }
            )
    return rows


def s6_view(rows: list[dict], root: Path, match: str) -> list[dict]:
    """S6 preparation's release chain per clip: which rows S6 would accept."""
    from cv.pipeline import upstream_gate_release as gate_release
    from cv.pipeline.s6_event_operating_point import restate
    from cv.pipeline.s6_labeled_stage import PIPELINE_COMPONENT_POLICY

    settings = {
        k: PIPELINE_COMPONENT_POLICY[k]
        for k in gate_release.GATE_RELEASE_KEYS
        if k in PIPELINE_COMPONENT_POLICY
    }
    floor = PIPELINE_COMPONENT_POLICY["automatic_event_operating_point"]
    by_clip = defaultdict(list)
    for r in rows:
        by_clip[r["clip"]].append(r)
    out = []
    mdir = root / match
    for clip_key, doc in by_clip.items():
        fps = next(float(r["location"]["fps"]) for r in doc if (r.get("location") or {}).get("fps"))
        context = gate_release.load_context(
            match_id=match,
            clip=clip_key.split("__")[-1],
            fps=fps,
            events_path=root / "event_emissions.json",
            camera_path=mdir / "camera_P_per_frame_v1.npz",
            ball_path=mdir / "ball_track_joint_native1080_arc_augmented_v2.csv",
            pose_path=next(mdir.glob("player_boxes_*_native_sided_v1.csv")),
        )
        doc, _ = gate_release.before_operating_point(copy.deepcopy(doc), settings, context)
        doc, _ = restate(doc, floor)
        doc, _ = gate_release.after_operating_point(doc, settings, context)
        frames = [float(r["frame"]) for r in doc]
        doc, _ = gate_release.release_band_abstentions(
            doc, settings, context, (min(frames), max(frames))
        )
        out.extend(doc)
    return out


def release_settings() -> dict:
    from cv.pipeline import upstream_gate_release as gate_release
    from cv.pipeline.s6_labeled_stage import PIPELINE_COMPONENT_POLICY

    return {
        "operating_point": PIPELINE_COMPONENT_POLICY["automatic_event_operating_point"],
        **{
            k: PIPELINE_COMPONENT_POLICY[k]
            for k in gate_release.GATE_RELEASE_KEYS
            if k in PIPELINE_COMPONENT_POLICY
        },
    }


class Evidence:
    """The crop detector's per-frame evidence (predictions sidecar, crop manifest), S4 track."""

    def __init__(self, predictions: Path, crop_manifest: Path, track: Path):
        z = np.load(predictions)
        self.z = {k: z[k] for k in z.files}
        self.pred = defaultdict(list)
        for i, (c, f) in enumerate(zip(self.z["clips"], self.z["frames"])):
            self.pred[(str(c), int(f))].append(i)
        self.crop = defaultdict(list)
        for r in _read(crop_manifest)["rows_index"]:
            self.crop[(r["clip"], int(r["frame"]))].append(r)
        self.track = {}
        with open(track) as fh:
            reader = csv.DictReader(fh)
            # The track's coordinate sidecar declares its space; native columns win.
            read, _, _ = native_point_reader(track, reader.fieldnames or [])
            for r in reader:
                f = int(r["frame"].removeprefix("f_").removesuffix(".jpg"))
                try:
                    self.track[(r["clip"], f)] = read(r)
                except ValueError:
                    pass


def synthesize(template: dict, peak: dict, fps: float, ev: Evidence) -> dict:
    f = float(peak["frame"])
    etype = peak["event_type"]
    row = {k: copy.deepcopy(v) for k, v in template.items() if k not in DROP_KEYS}
    row.update(
        event_type=etype,
        frame=f,
        candidate_frame=f,
        abstain=False,
        model_abstain=False,
        pre_impulse_abstain=False,
        gate_held=False,
        pre_impulse_gate_held=False,
        point_gate_verdict="retain",
        point_gate_failure_reasons=[],
        pre_impulse_point_gate_failure_reasons=[],
        confidence=SYNTH_MARGINAL,
        path_marginal=SYNTH_MARGINAL,
        acceptance_marginal=SYNTH_MARGINAL,
        abstention_gap=1.0 - SYNTH_MARGINAL,
        on_best_path=True,
        path_vote=1.0,
        time_neighborhood_status="unavailable_secondary_spotter_row",
    )
    row["unconditioned_decoder"] = {
        "abstain": False,
        "acceptance_marginal": SYNTH_MARGINAL,
        "decision_threshold": row["decision_threshold"],
        "emitted": True,
        "on_best_path": True,
        "path_marginal": SYNTH_MARGINAL,
    }
    if isinstance(row.get("tracking_arc_gate"), dict):
        row["tracking_arc_gate"] = {**row["tracking_arc_gate"], "emission_frame": f}
    loc = copy.deepcopy(template["location"])
    loc.update(frame_subpixel=f, time_seconds=(f - 1.0) / fps)
    key = (peak["clip_key"], int(f))
    preds, crops = ev.pred.get(key, []), ev.crop.get(key, [])
    record = {
        "source": SOURCE,
        "score": peak["score"],
        "frame": int(f),
        "source_pts": peak["pts"],
        "source_seconds": peak["seconds"],
        "template": {"event_type": template["event_type"], "frame": template["frame"]},
        "crop_rows_at_frame": len(preds),
    }
    if preds and crops:
        i, c = preds[0], crops[0]
        z = ev.z
        loc["image_x"] = float(z["centres"][i, 0] + z["xy"][i, 0] * CROP_HALF_WIDTH)
        loc["image_y"] = float(z["centres"][i, 1] + z["xy"][i, 1] * CROP_HALF_HEIGHT)
        loc["track_observed"] = bool(z["track_observed"][i])
        for axis in ("x", "y"):
            v = c.get(f"court_{axis}")
            loc[f"court_{axis}_fraction"] = (
                float(v) if v is not None and np.isfinite(float(v)) else None
            )
        if "court_geometry" in c:
            loc["court_transport"] = dict(c["court_geometry"])
        probs = z["probabilities"][i]
        row["class_probabilities"] = {n: float(probs[j]) for j, n in enumerate(DECODER_CLASSES)}
        row["time_distribution"] = {
            **template.get("time_distribution", {}),
            "offset_frames": [float(v) for v in z["time_pmf_offsets"][i]],
            "probabilities": [float(v) for v in z["time_pmf"][i]],
        }
        record |= {"location": "v3_crop_row", "class_probabilities": "v3_crop_row"}
    else:
        if key in ev.track:
            loc["image_x"], loc["image_y"] = ev.track[key]
            loc["track_observed"] = True
            record["location"] = "s4_track_no_crop_row"
        else:
            loc["track_observed"] = False
            record["location"] = "copied_template_no_track"
        loc["court_x_fraction"] = loc["court_y_fraction"] = None
        transport = dict(loc.get("court_transport") or {})
        transport.update(
            frame=int(f),
            reliable_per_frame=False,
            held=True,
            source="unavailable:secondary_spotter_no_crop_row",
        )
        loc["court_transport"] = transport
        s = float(peak["score"])
        row["class_probabilities"] = {
            n: (s if n == etype else 1.0 - s if n == "none" else 0.0) for n in DECODER_CLASSES
        }
        record["class_probabilities"] = "spotter_score"
    if isinstance(loc.get("court_transport"), dict):
        loc["court_transport"]["frame"] = int(f)
    row["location"] = loc
    row["probability"] = float(row["class_probabilities"][etype])
    row[PROVENANCE_KEY] = record
    return row


def union_rows(rows: list[dict], released: list[dict], peak_rows: list[dict], fps: float, ev):
    """(merged rows, added rows, stats): the frozen rule over one match's primary rows."""
    accepted = defaultdict(list)
    for r in released:
        if r["event_type"] in TYPES and r.get("abstain") is False:
            accepted[(r["clip"], r["event_type"])].append(float(r["frame"]))
    templates = defaultdict(list)
    for r in rows:
        if r["event_type"] != "point_end" and "decision_threshold" in r:
            templates[r["clip"]].append(r)
    added, stats = [], Counter()
    for p in peak_rows:
        if p["score"] < THRESHOLD or p["event_type"] not in TYPES:
            continue
        stats["peaks_ge_threshold"] += 1
        near = [
            f
            for f in accepted[(p["clip_key"], p["event_type"])]
            if abs(f - p["frame"]) / fps <= GAP_S + 1e-9
        ]
        if near:
            stats["excluded_by_accepted"] += 1
            continue
        pool = templates.get(p["clip_key"]) or []
        if not pool:
            stats["no_template_in_clip"] += 1
            continue
        same = [r for r in pool if r["event_type"] == p["event_type"]] or pool
        template = min(same, key=lambda r: (abs(float(r["frame"]) - p["frame"]), r["frame"]))
        row = synthesize(template, p, fps, ev)
        stats[f"added_{p['event_type']}"] += 1
        stats[f"location_{row[PROVENANCE_KEY]['location']}"] += 1
        added.append(row)
    # Primary rows keep their order; each added row goes after the last same-clip primary row
    # whose frame is <= its own (or before the clip's first row).
    merged = list(rows)
    for row in sorted(added, key=lambda r: float(r["frame"])):
        same = [i for i, r in enumerate(merged) if r["clip"] == row["clip"]]
        before = [i for i in same if float(merged[i]["frame"]) <= float(row["frame"])]
        merged.insert(before[-1] + 1 if before else same[0], row)
    return merged, added, stats


def match_fps(rows: list[dict]) -> float:
    rates = {float(r["location"]["fps"]) for r in rows if (r.get("location") or {}).get("fps")}
    if len(rates) != 1:
        raise ValueError(f"primary emissions declare {sorted(rates)} fps; expected one")
    return rates.pop()


def union_cmd(args) -> None:
    root, match = args.root, args.match_id
    emissions = root / "event_emissions.json"
    primary = emissions.with_name(emissions.stem + PRIMARY_SUFFIX)
    rows = _read(emissions)
    if any(PROVENANCE_KEY in r for r in rows):
        raise ValueError(f"{emissions} already holds secondary rows; rerun event inference")
    primary.write_bytes(emissions.read_bytes())
    scores_manifest = root / SCORES_DIR / "manifest.json"
    if _read(scores_manifest)["provenance"]["models"][0]["files"] != verify_pin():
        raise ValueError("spotter scores were made by a different model than the pin")
    predictions = emissions.with_suffix(".predictions.npz")
    crop_manifest = root / "event_crops_v1" / "manifest.json"
    track = root / match / "ball_track_joint_native1080_arc_augmented_v2.csv"
    added: list[dict] = []
    stats: Counter = Counter()
    merged = rows
    if rows:
        released = s6_view(rows, root, match)
        ev = Evidence(predictions, crop_manifest, track)
        merged, added, stats = union_rows(rows, released, clip_peaks(root, match), match_fps(rows), ev)  # fmt: skip
        if [r for r in merged if PROVENANCE_KEY not in r] != rows:
            raise AssertionError("primary rows changed")
    record = {
        "schema": UNION_SCHEMA,
        "rule": RULE,
        "release_settings": release_settings(),
        "primary": provenance.file_record(primary, role="primary_event_emissions"),
        "spotter_scores": provenance.file_record(scores_manifest, role="event_spotter_scores"),
        "inputs": [
            provenance.file_record(p, role=role)
            for p, role in (
                (predictions, "event_classifier_predictions"),
                (crop_manifest, "event_crop_manifest"),
                (track, "ball_track"),
            )
            if p.is_file()
        ],
        "stats": dict(stats),
        "added": [
            {k: r[k] for k in ("clip", "event_type", "frame")} | r[PROVENANCE_KEY] for r in added
        ],
    }
    emissions.write_text(json.dumps(merged, indent=2, sort_keys=True) + "\n")
    record["union"] = provenance.file_record(emissions, role="typed_event_emissions")
    _write(root / UNION_RECORD, record, indent=1, sort_keys=True)
    manifest_path = emissions.with_suffix(".manifest.json")
    manifest = _read(manifest_path)
    manifest["secondary_event_union"] = {
        "record": provenance.file_record(root / UNION_RECORD, role="event_spotter_union"),
        "primary": record["primary"],
        "union": record["union"],
        "added_rows": len(added),
        "model": SOURCE,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(f"spotter union {match}: {json.dumps(dict(stats), sort_keys=True)}", flush=True)


# ------------------------------------------------------------------------------- runner


def commands(python: str, root: Path, match_id: str, video: Path, fps: float, device: int):
    """The two commands ``event_inference`` runs after the primary detector when on."""
    script = str(Path(__file__).resolve())
    base = ["--root", str(root), "--match-id", match_id]
    return [
        [python, "-I", script, "infer", *base, "--video", str(video), "--fps", repr(float(fps)),
         "--device", f"cuda:{device}"],
        [python, "-I", script, "union", *base],
    ]  # fmt: skip


def stage_commands(primary: list[list[str]], *, enabled: bool, **kwargs) -> list[list[str]]:
    """``event_inference``'s commands: the primary ones, plus infer + union when enabled."""
    return [*primary, *(commands(**kwargs) if enabled else [])]


def stage_fingerprint(stage_commands: list[list[str]]) -> list[str]:
    """The stage identity command: the primary command alone, or every command joined."""
    if len(stage_commands) == 1:
        return stage_commands[0]
    return [part for command in stage_commands for part in command]


def stage_inputs() -> list[Path]:
    return [PIN_DIR / name for name in PIN] + [Path(__file__).resolve()]


def stage_outputs(root: Path) -> list[Path]:
    return [
        root / SCORES_DIR / "manifest.json",
        root / UNION_RECORD,
        root / ("event_emissions" + PRIMARY_SUFFIX),
    ]


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("infer")
    p.add_argument("--root", type=Path, required=True, help="upstream root (event_emissions.json)")
    p.add_argument("--match-id", required=True)
    p.add_argument("--video", type=Path, required=True)
    p.add_argument("--fps", type=float, required=True)
    p.add_argument("--device", default="cuda:0")
    p = sub.add_parser("union")
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--match-id", required=True)
    args = parser.parse_args(argv)
    {"infer": infer_cmd, "union": union_cmd}[args.cmd](args)


if __name__ == "__main__":
    main()
