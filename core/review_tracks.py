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


def declared_truth(rec: dict) -> Optional[dict]:
    """The ground truth written into a detection at recording time (run context or seating map)."""
    if rec.get("non_mate") is True:
        return {"non_mate": True}
    if rec.get("true_person_id") is not None:
        return {"true_person_id": int(rec["true_person_id"])}
    return None


def _same_truth(a: Optional[dict], b: Optional[dict]) -> bool:
    if not a or not b:
        return False
    if a.get("non_mate") or b.get("non_mate"):
        return bool(a.get("non_mate")) and bool(b.get("non_mate"))
    return a.get("true_person_id") == b.get("true_person_id")


def save_labels(folder: str, session_id: str, rows: List[dict],
                declared: Optional[Dict[str, dict]] = None, reason: Optional[str] = None,
                root: Optional[Path] = None) -> dict:
    """Store ground truth for a set of detections. Last write wins, per detection key.

    `rows` carry camera_id / frame_index / face_id plus either `true_person_id` or `non_mate`.
    `declared` maps detection key → the GT written at recording time: when a label contradicts it,
    the label is a **correction a posteriori** and keeps the original value and the motive, so the
    export can say exactly what was changed and why. Without a declared GT it is an assignment.
    Nothing is written inside the session folder: the experiment copy stays byte-identical.
    """
    store = load_labels(folder, root)
    store.setdefault("schema", _SCHEMA_LABELS)
    sessions = store.setdefault("sessions", {})
    entry = sessions.setdefault(session_id, {})
    now = datetime.now().isoformat(timespec="seconds")
    n_corr = n_assign = n_confirm = 0
    for r in rows:
        key = det_key(r["camera_id"], r["frame_index"], r["face_id"])
        truth = {"non_mate": True} if r.get("non_mate") is True \
            else {"true_person_id": int(r["true_person_id"])}
        original = (declared or {}).get(key)
        if original is None:
            truth["kind"] = "assegnazione"
            n_assign += 1
        elif _same_truth(original, truth):
            truth["kind"] = "conferma"
            n_confirm += 1
        else:
            truth["kind"] = "correzione"
            truth["original"] = original
            if reason:
                truth["reason"] = reason
            n_corr += 1
        truth["at"] = now
        if r.get("track_id") is not None:
            truth["track_id"] = int(r["track_id"])
        entry[key] = truth
    store["updated_at"] = now
    _save_json(_campaign_dir(folder, root) / LABELS_FILE, store)
    return {"saved": len(rows), "corrections": n_corr, "assignments": n_assign,
            "confirmations": n_confirm}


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
        if truth.get("track_id") is not None:
            row["track_id"] = int(truth["track_id"])   # lets the metrics keep one event per person
        if truth.get("non_mate") is True:
            row["non_mate"] = True
        elif truth.get("true_person_id") is not None:
            row["true_person_id"] = int(truth["true_person_id"])
        else:
            continue
        rows.append(row)
    return rows


def uniqueness_conflicts(folder: str, session_id: str, new_rows: Optional[List[dict]] = None,
                         root: Optional[Path] = None) -> List[dict]:
    """Frames where the same enrolled identity is the GROUND TRUTH of two different faces.

    One person cannot be in two places of the same frame: the constraint the recogniser lacks has
    to hold at least for the ground truth. Checked over the review labels, with `new_rows` (not yet
    saved) applied on top. Non-mate is not an identity, so it never conflicts. The GT declared at
    recording time is left out on purpose: in a "crossing" session it is stamped on every face, and
    that is the problem the exclusion rule handles, not a labelling mistake to block here.
    """
    truth: Dict[str, Tuple[Optional[int], Optional[int]]] = {}   # key → (person_id, track_id)
    for key, lab in session_labels(folder, session_id, root).items():
        truth[key] = (lab.get("true_person_id"), lab.get("track_id"))
    for r in new_rows or []:
        pid = None if r.get("non_mate") else r.get("true_person_id")
        truth[det_key(r["camera_id"], r["frame_index"], r["face_id"])] = (
            int(pid) if pid is not None else None, r.get("track_id"))
    by_frame: Dict[Tuple[str, int, int], List[Tuple[int, Optional[int]]]] = {}
    for key, (pid, tid) in truth.items():
        if pid is None:
            continue
        camera_id, frame_index, face_id = key.rsplit("|", 2)
        by_frame.setdefault((camera_id, int(frame_index), int(pid)), []).append((int(face_id), tid))
    groups: Dict[Tuple[int, Tuple], List[int]] = {}
    for (camera_id, frame_index, pid), faces in by_frame.items():
        if len({f for f, _ in faces}) >= 2:
            tracks = tuple(sorted({t for _, t in faces if t is not None}))
            groups.setdefault((pid, tracks), []).append(frame_index)
    out = []
    for (pid, tracks), frames in sorted(groups.items()):
        frames.sort()
        out.append({"person_id": pid, "track_ids": list(tracks), "n_frames": len(frames),
                    "first_frame": frames[0], "last_frame": frames[-1]})
    return out


def labelling_progress(folder: str, session_id: str, root: Optional[Path] = None) -> dict:
    """Sound tracks with / without a review label (majority of their detections)."""
    entry = session_tracks(folder, session_id, root)
    if not entry:
        return {"tracks_built": False, "sound": 0, "labelled": 0, "unlabelled": []}
    labels = session_labels(folder, session_id, root)
    sound = [t for t in entry.get("tracks") or [] if not t.get("ambiguous")]
    labelled, missing = 0, []
    for t in sound:
        hit = sum(1 for f, i in t.get("dets") or [] if det_key(t["camera_id"], f, i) in labels)
        if hit * 2 > len(t.get("dets") or []):
            labelled += 1
        else:
            missing.append(t["track_id"])
    return {"tracks_built": True, "sound": len(sound), "labelled": labelled, "unlabelled": missing}


def campaign_of(session_dir: Path) -> Optional[str]:
    """The campaign folder a session directory belongs to (its parent, when that is a campaign)."""
    parent = session_dir.parent
    return parent.name if (parent / "campaign.json").is_file() else None


# ── group inventory + exclusion rule (applied identically to every session that meets it) ─────

# A session is in scope when the protocol put more than one person in front of the camera: that is
# read from the *declared* subjects, never from what the model did. Single crossings are out of
# scope even when a stray background face appears — that case is documented separately.
MIN_COVERAGE = 0.80
EXCLUSION_REASON = ("GT non recuperabile: verità a terra per volto non affidabile né ricostruibile "
                    "(copertura delle tracce sane {:.0%} < {:.0%})")


def _faces_hist(dets: List[dict]) -> Dict[int, int]:
    per: Dict[int, int] = {}
    for d in dets:
        per[int(d["frame_index"])] = per.get(int(d["frame_index"]), 0) + 1
    hist: Dict[int, int] = {}
    for n in per.values():
        hist[n] = hist.get(n, 0) + 1
    return hist


def _unstable_face_ids(dets: List[dict]) -> Tuple[int, int]:
    """face_ids carrying two or more identities with ≥10% share each: proof that face_id is not
    following one person."""
    by: Dict[int, Dict[str, int]] = {}
    for d in dets:
        slot = by.setdefault(int(d["face_id"]), {})
        name = d.get("predicted_identity") or "?"
        slot[name] = slot.get(name, 0) + 1
    unstable = 0
    for counts in by.values():
        total = float(sum(counts.values()))
        if sum(1 for v in counts.values() if v >= 0.1 * total) >= 2:
            unstable += 1
    return unstable, len(by)


def _gt_mode(meta: dict, dets: List[dict]) -> str:
    declared = [d for d in dets if declared_truth(d) is not None]
    if not declared:
        return "nessuna"
    if meta.get("session_type") == "common" and any(d.get("subject_label") for d in declared):
        return "posizionale"
    return "run (stessa GT su tutti i volti del frame)"


def session_inventory(session_dir: Path, folder: str, state: dict,
                      root: Optional[Path] = None) -> Optional[dict]:
    """One row of the group inventory, or None when the session is not in scope."""
    from core.collisions import session_collisions
    from core.validation_metrics import compute_session_metrics
    try:
        meta = json.loads((session_dir / "session.json").read_text(encoding="utf-8"))
    except Exception:
        return None
    subjects = meta.get("subjects_full") or []
    if len(subjects) < 2:
        return None
    sid = meta.get("session_id", session_dir.name)
    dets = _read_detections(session_dir)
    rec = reconstruct(session_dir, float(meta.get("threshold") or 0.5)) if dets else {"tracks": []}
    sound = [t for t in rec["tracks"] if not t["ambiguous"]]
    coverage = (sum(t["n"] for t in sound) / float(len(dets))) if dets else 0.0
    unstable, n_fid = _unstable_face_ids(dets)
    coll = session_collisions(session_dir) if dets else {}
    st = (state.get("sessions") or {}).get(sid) or {}
    review = session_labels(folder, sid, root)
    n_frames_all = len({int(d["frame_index"]) for d in dets}) or 1
    # People actually in scene = sound tracks present for at least 10% of the session.
    scene = [t for t in sound if t["n"] >= 0.1 * n_frames_all]
    in_scene = len(scene)
    counts = None
    if dets:
        counts = compute_session_metrics(session_dir,
                                         extra_labels=label_rows(folder, sid, root))["counts"]
    if not dets:
        criterion, proposal = "non misurabile (nessun rilevamento)", "da escludere"
    elif coverage < MIN_COVERAGE:
        criterion, proposal = "soddisfatto", "da escludere"
    else:
        criterion = "non soddisfatto"
        if _gt_mode(meta, dets).startswith("run"):
            proposal = "da correggere"       # declared GT stamped on every face of the frame
        elif in_scene > len(subjects):
            proposal = "da correggere"       # fewer subjects declared than people in scene
        else:
            proposal = "etichettabile"
    return {
        "session_id": sid,
        "profile": meta.get("profile") or (meta.get("performance") or {}).get("profile"),
        "session_type": meta.get("session_type"),
        "preset": (list((meta.get("presets") or {}).keys()) or [None])[0],
        "start": meta.get("start"), "end": meta.get("end"),
        "n_frames": len({int(d["frame_index"]) for d in dets}),
        "n_records": len(dets),
        "faces_per_frame": _faces_hist(dets),
        "declared": [s.get("label") for s in subjects],
        "gt_mode": _gt_mode(meta, dets) if dets else "—",
        "labelled_declared": sum(1 for d in dets if declared_truth(d) is not None),
        "labelled_review": len(review),
        "face_id_unstable": unstable, "face_id_total": n_fid,
        "tracks": len(rec["tracks"]), "tracks_sound": len(sound),
        "coverage": round(coverage, 4),
        "collisions_accepted": coll.get("n_frames_accepted_collision", 0),
        "collisions_latent": coll.get("n_frames_latent_collision", 0),
        "excluded": bool(st.get("excluded")), "exclusion_reason": st.get("reason"),
        "gt_correction": st.get("gt_correction"),
        "declared_n": len(subjects),
        "in_scene": in_scene,
        # Seat positions (median x-centre of each person in scene, left → right). Shown to compare
        # recordings, NEVER used to copy labels across them: twins can swap places between takes.
        "positions": sorted(int((t["x_min"] + t["x_max"]) / 2) for t in scene),
        "progress": labelling_progress(folder, sid, root),
        "conflicts": uniqueness_conflicts(folder, sid, root=root),
        "criterion": criterion,
        "proposal": proposal,
        "proposed_reason": (EXCLUSION_REASON.format(coverage, MIN_COVERAGE)
                            if criterion == "soddisfatto" else
                            "sessione vuota: nessun rilevamento da misurare" if not dets else None),
        "current_outcome": ({k: v for k, v in (counts or {}).get("verdicts", {}).items() if v}
                            if counts else None),
        "current_events": ({"mate": counts.get("mate_events"), "non_mate": counts.get("non_mate_events")}
                           if counts else None),
    }


def group_inventory(folder: str, root: Optional[Path] = None) -> dict:
    """Every multi-subject session of a campaign, with the exclusion rule evaluated on each."""
    from core.review import load_state
    camp = _campaign_dir(folder, root)
    state = load_state(folder)
    rows = []
    for sd in sorted(p for p in camp.iterdir() if p.is_dir()):
        row = session_inventory(sd, folder, state, root)
        if row is not None:
            rows.append(row)
    return {
        "campaign": folder,
        "rule": {
            "scope": "sessioni con almeno 2 soggetti dichiarati a monte (definito dal protocollo, "
                     "non dall'esito)",
            "criterion": "copertura delle tracce sane < {:.0%} dei record, oppure nessun rilevamento"
                         .format(MIN_COVERAGE),
            "min_coverage": MIN_COVERAGE,
            "why": "senza tracce affidabili la verità a terra per volto non è ricostruibile: "
                   "assegnarla sarebbe inventarla",
        },
        "sessions": rows,
        "meeting_criterion": [r["session_id"] for r in rows if r["proposal"] == "da escludere"],
    }
