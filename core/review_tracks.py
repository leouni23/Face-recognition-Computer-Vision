"""Offline track reconstruction for multi-face sessions, plus the review-side label store.

Why this exists: `face_id` in `detections.jsonl` is `enumerate(details)` (see
`core/validation.py`) — the index of a face *inside one frame*, not a person followed over time.
With one subject in scene it is always 0 and nothing breaks; with a group in scene the order can
change between consecutive frames, so grouping detections by `face_id` mixes people together and
any identity assigned to such a "track" would be invented ground truth. The optimized profile's
tracker does not help: it only caches embeddings, it never names the records.

So we rebuild the tracks *a posteriori* from the boxes, reusing the very same IoU tracker the
optimized profile runs live (`core.tracker.FaceTracker`, boxes are `(top, right, bottom, left)`).
Nothing is written into the experiment tree: tracks and the ground truth assigned during review
live beside `review_state.json`, in the campaign folder, as their own files.
"""
import json
import os
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from loguru import logger

from core.review import review_root
from core.tracker import FaceTracker

TRACKS_FILE = "review_tracks.json"
LABELS_FILE = "review_labels.json"

_SCHEMA_TRACKS = "faceid-review-tracks/1"
_SCHEMA_LABELS = "faceid-review-labels/1"

# Association parameters. `max_age` matches `_EVENT_GAP_FRAMES` in core/validation_metrics.py so a
# gap that the metrics still consider the same event does not split a track either.
IOU_THR = 0.3
MAX_AGE = 15
MIN_FRAMES = 3      # a track shorter than this is noise, not a person
JUMP_RATIO = 0.5    # centre displacement over box width above which the association is suspect
MIN_FILL = 0.5      # detections over frames spanned: below this the track stitched across holes


# ── stores (campaign folder, beside review_state.json — never inside a session) ────────────────


def _campaign_dir(folder: str, root: Optional[Path] = None) -> Path:
    return (Path(root) if root else review_root()) / folder


def _load_json(path: Path, default: dict) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return dict(default)


def _save_json(path: Path, data: dict) -> None:
    """Atomic write (tmp + os.replace): a crash can never leave a half-written store."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=".{}.".format(path.name), suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2, ensure_ascii=False, sort_keys=True)
        os.replace(tmp, str(path))
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def load_tracks(folder: str, root: Optional[Path] = None) -> dict:
    return _load_json(_campaign_dir(folder, root) / TRACKS_FILE,
                      {"schema": _SCHEMA_TRACKS, "sessions": {}})


def load_labels(folder: str, root: Optional[Path] = None) -> dict:
    return _load_json(_campaign_dir(folder, root) / LABELS_FILE,
                      {"schema": _SCHEMA_LABELS, "sessions": {}})


# ── reconstruction ─────────────────────────────────────────────────────────────────────────────


def det_key(camera_id, frame_index, face_id) -> str:
    return "{}|{}|{}".format(camera_id, int(frame_index), int(face_id))


def _read_detections(session_dir: Path) -> List[dict]:
    out = []
    p = session_dir / "detections.jsonl"
    if not p.is_file():
        return out
    with p.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except ValueError:
                    continue
    return out


def _centre(bbox) -> Tuple[float, float]:
    top, right, bottom, left = bbox
    return ((left + right) / 2.0, (top + bottom) / 2.0)


def _ambiguity(dets: List[dict]) -> Optional[str]:
    """Why this track cannot carry a label, or None when it is sound.

    Three conservative reasons: too few frames to be a person; a track so sparse that it survived
    only by bridging holes (measured on a lateral session, this is what stitched two different
    people together); or a jump between consecutive detections larger than half a face — the
    signature of IoU losing a fast mover.
    """
    if len(dets) < MIN_FRAMES:
        return "traccia troppo breve ({} frame)".format(len(dets))
    span = int(dets[-1]["frame_index"]) - int(dets[0]["frame_index"]) + 1
    if span > 0 and len(dets) / float(span) < MIN_FILL:
        return "traccia rada: {} rilevamenti su {} frame".format(len(dets), span)
    for a, b in zip(dets, dets[1:]):
        ax, ay = _centre(a["bbox"])
        bx, by = _centre(b["bbox"])
        width = max(1.0, (a["bbox"][1] - a["bbox"][3] + b["bbox"][1] - b["bbox"][3]) / 2.0)
        if ((bx - ax) ** 2 + (by - ay) ** 2) ** 0.5 > JUMP_RATIO * width:
            return "salto di posizione fra i frame {} e {}".format(a["frame_index"], b["frame_index"])
    return None


def _median(values: List[float]) -> Optional[float]:
    vals = sorted(v for v in values if v is not None)
    if not vals:
        return None
    mid = len(vals) // 2
    return vals[mid] if len(vals) % 2 else (vals[mid - 1] + vals[mid]) / 2.0


def reconstruct(session_dir: Path, threshold: float = 0.5) -> dict:
    """Rebuild per-person tracks for one session. Pure analysis: reads, never writes."""
    dets = _read_detections(session_dir)
    if not dets:
        return {"n_tracks": 0, "tracks": [], "n_detections": 0, "cameras": []}

    by_cam: Dict[str, List[dict]] = {}
    for d in dets:
        by_cam.setdefault(str(d.get("camera_id")), []).append(d)

    tracks_out: List[dict] = []
    next_label = 0
    for cam in sorted(by_cam):
        rows = by_cam[cam]
        by_frame: Dict[int, List[dict]] = {}
        for d in rows:
            by_frame.setdefault(int(d["frame_index"]), []).append(d)
        tracker = FaceTracker(iou_thr=IOU_THR, max_age=MAX_AGE)
        members: Dict[int, List[dict]] = {}
        lo, hi = min(by_frame), max(by_frame)
        for fi in range(lo, hi + 1):
            # Step on *every* frame in the range, including the empty ones: that is what ages a
            # track out across a hole, exactly like the live tracker does.
            frame_dets = sorted(by_frame.get(fi, []), key=lambda r: int(r["face_id"]))
            assoc = tracker.step([tuple(r["bbox"]) for r in frame_dets])
            for (tid, _emb), rec in zip(assoc, frame_dets):
                members.setdefault(tid, []).append(rec)

        for tid in sorted(members, key=lambda t: (-len(members[t]), t)):
            group = sorted(members[tid], key=lambda r: int(r["frame_index"]))
            next_label += 1
            dists = [r.get("raw_cosine_distance") for r in group]
            xs = [_centre(r["bbox"])[0] for r in group]
            preds: Dict[str, int] = {}
            for r in group:
                name = r.get("predicted_identity") or "?"
                preds[name] = preds.get(name, 0) + 1
            reason = _ambiguity(group)
            tracks_out.append({
                "track_id": next_label,
                "camera_id": cam,
                "n": len(group),
                "first_frame": int(group[0]["frame_index"]),
                "last_frame": int(group[-1]["frame_index"]),
                "x_min": int(min(xs)), "x_max": int(max(xs)),
                "median_distance": _median(dists),
                "accepted": sum(1 for v in dists if v is not None and v < threshold),
                "predicted": preds,
                "ambiguous": reason is not None,
                "ambiguous_reason": reason,
                "dets": [[int(r["frame_index"]), int(r["face_id"])] for r in group],
            })

    return {"n_tracks": len(tracks_out), "tracks": tracks_out,
            "n_detections": len(dets), "cameras": sorted(by_cam)}


def build_tracks(folder: str, session_id: str, session_dir: Path,
                 threshold: float = 0.5, root: Optional[Path] = None) -> dict:
    """Reconstruct one session's tracks and persist them in the campaign's review store."""
    result = reconstruct(session_dir, threshold)
    store = load_tracks(folder, root)
    store.setdefault("schema", _SCHEMA_TRACKS)
    store.setdefault("sessions", {})
    store["sessions"][session_id] = {
        "built_at": datetime.now().isoformat(timespec="seconds"),
        "params": {"iou_thr": IOU_THR, "max_age": MAX_AGE,
                   "min_frames": MIN_FRAMES, "jump_ratio": JUMP_RATIO},
        "n_tracks": result["n_tracks"],
        "n_detections": result["n_detections"],
        "tracks": result["tracks"],
    }
    store["updated_at"] = datetime.now().isoformat(timespec="seconds")
    _save_json(_campaign_dir(folder, root) / TRACKS_FILE, store)
    logger.info("[Review] Tracce ricostruite per {}: {} tracce ({} ambigue)".format(
        session_id, result["n_tracks"],
        sum(1 for t in result["tracks"] if t["ambiguous"])))
    return result


def session_tracks(folder: str, session_id: str, root: Optional[Path] = None) -> Optional[dict]:
    return (load_tracks(folder, root).get("sessions") or {}).get(session_id)


def track_map(folder: str, session_id: str, root: Optional[Path] = None) -> Dict[str, int]:
    """detection key → track_id, for overlaying `track_id` onto the detections served to the UI."""
    entry = session_tracks(folder, session_id, root)
    if not entry:
        return {}
    out: Dict[str, int] = {}
    for tr in entry.get("tracks") or []:
        for frame_index, face_id in tr.get("dets") or []:
            out[det_key(tr["camera_id"], frame_index, face_id)] = tr["track_id"]
    return out


def ambiguous_tracks(folder: str, session_id: str, root: Optional[Path] = None) -> Dict[int, str]:
    entry = session_tracks(folder, session_id, root)
    if not entry:
        return {}
    return {t["track_id"]: t.get("ambiguous_reason") or "ambigua"
            for t in (entry.get("tracks") or []) if t.get("ambiguous")}


# ── review-side ground truth ───────────────────────────────────────────────────────────────────


def save_labels(folder: str, session_id: str, rows: List[dict], root: Optional[Path] = None) -> int:
    """Store ground truth for a set of detections. Last write wins, per detection key.

    `rows` carry camera_id / frame_index / face_id plus either `true_person_id` or `non_mate`.
    Nothing is written inside the session folder: the experiment copy stays byte-identical.
    """
    store = load_labels(folder, root)
    store.setdefault("schema", _SCHEMA_LABELS)
    sessions = store.setdefault("sessions", {})
    entry = sessions.setdefault(session_id, {})
    for r in rows:
        key = det_key(r["camera_id"], r["frame_index"], r["face_id"])
        truth = {"non_mate": True} if r.get("non_mate") is True \
            else {"true_person_id": int(r["true_person_id"])}
        truth["at"] = datetime.now().isoformat(timespec="seconds")
        if r.get("track_id") is not None:
            truth["track_id"] = int(r["track_id"])
        entry[key] = truth
    store["updated_at"] = datetime.now().isoformat(timespec="seconds")
    _save_json(_campaign_dir(folder, root) / LABELS_FILE, store)
    return len(rows)


def clear_labels(folder: str, session_id: str, keys: Optional[List[str]] = None,
                 root: Optional[Path] = None) -> int:
    """Drop labels for a session (all of them, or the given detection keys)."""
    store = load_labels(folder, root)
    entry = (store.get("sessions") or {}).get(session_id)
    if not entry:
        return 0
    removed = 0
    if keys is None:
        removed = len(entry)
        store["sessions"].pop(session_id, None)
    else:
        for k in keys:
            if entry.pop(k, None) is not None:
                removed += 1
    store["updated_at"] = datetime.now().isoformat(timespec="seconds")
    _save_json(_campaign_dir(folder, root) / LABELS_FILE, store)
    return removed


def session_labels(folder: str, session_id: str, root: Optional[Path] = None) -> Dict[str, dict]:
    return ((load_labels(folder, root).get("sessions") or {}).get(session_id) or {})


def label_rows(folder: str, session_id: str, root: Optional[Path] = None) -> List[dict]:
    """Review labels in the same shape as a `labels.jsonl` row, for the metric layer."""
    rows = []
    for key, truth in sorted(session_labels(folder, session_id, root).items()):
        try:
            camera_id, frame_index, face_id = key.rsplit("|", 2)
        except ValueError:
            continue
        row = {"camera_id": camera_id, "frame_index": int(frame_index), "face_id": int(face_id)}
        if truth.get("non_mate") is True:
            row["non_mate"] = True
        elif truth.get("true_person_id") is not None:
            row["true_person_id"] = int(truth["true_person_id"])
        else:
            continue
        rows.append(row)
    return rows


def campaign_of(session_dir: Path) -> Optional[str]:
    """The campaign folder a session directory belongs to (its parent, when that is a campaign)."""
    parent = session_dir.parent
    return parent.name if (parent / "campaign.json").is_file() else None
