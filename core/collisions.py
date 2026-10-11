"""Identity collisions: the same identity assigned to two or more faces in one frame.

This is not an ordinary false positive. Identity is decided **independently for each face**, with
no uniqueness constraint inside a frame, so nothing in the system notices when two people are
called the same person at the same instant — a condition that is logically impossible in an
access-control reading. Observed on identical twins, where the enrolled one and the non-enrolled
one collide.

Two levels are reported:

* **accepted** — two faces share the same `predicted_person_id` (both under threshold). The
  collision is live: that is what the operator saw on screen.
* **latent** — two faces share the same `best_match_person_id` while at least one is rejected.
  The ambiguity is already there; only the threshold is hiding it.

Pure analysis over the recorded JSONL: it reads, it never writes, and it is kept out of
`core/validation_metrics.py` on purpose so the published metrics stay bit-identical.
"""
import json
from pathlib import Path
from typing import Dict, List, Optional

_GAP_FRAMES = 15  # frames of quiet before the same collision counts as a new episode


def _read_jsonl(path: Path) -> List[dict]:
    out = []
    if not path.is_file():
        return out
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except ValueError:
                    continue
    return out


def _threshold(session_dir: Path, default: float = 0.5) -> float:
    try:
        meta = json.loads((session_dir / "session.json").read_text(encoding="utf-8"))
        return float(meta.get("threshold") or default)
    except Exception:
        return default


def _episodes(frames: List[dict]) -> List[dict]:
    """Contiguous runs of colliding frames (small gaps tolerated), one episode each."""
    out = []
    run = [frames[0]]
    for f in frames[1:]:
        if f["frame"] - run[-1]["frame"] <= _GAP_FRAMES:
            run.append(f)
        else:
            out.append(run)
            run = [f]
    out.append(run)
    return out


def _face(rec: dict, track_map: Optional[Dict[str, int]]) -> dict:
    key = "{}|{}|{}".format(rec.get("camera_id"), int(rec["frame_index"]), int(rec["face_id"]))
    return {
        "face_id": int(rec["face_id"]),
        "track_id": (track_map or {}).get(key),
        "distance": rec.get("raw_cosine_distance"),
        "bbox": rec.get("bbox"),            # (top, right, bottom, left)
        "predicted_identity": rec.get("predicted_identity"),
    }


def session_collisions(session_dir: Path, track_map: Optional[Dict[str, int]] = None) -> dict:
    """Collisions in one session, grouped into episodes per identity and per level."""
    dets = _read_jsonl(session_dir / "detections.jsonl")
    threshold = _threshold(session_dir)
    by_frame: Dict[int, List[dict]] = {}
    for d in dets:
        by_frame.setdefault(int(d["frame_index"]), []).append(d)

    hits: Dict[tuple, List[dict]] = {}
    frames_accepted, frames_latent = set(), set()
    for fi in sorted(by_frame):
        rows = by_frame[fi]
        accepted: Dict[int, List[dict]] = {}
        best: Dict[int, List[dict]] = {}
        for r in rows:
            pid = r.get("predicted_person_id")
            if pid is not None:
                accepted.setdefault(int(pid), []).append(r)
            bid = r.get("best_match_person_id")
            if bid is not None:
                best.setdefault(int(bid), []).append(r)
        for pid, group in accepted.items():
            if len(group) >= 2:
                frames_accepted.add(fi)
                hits.setdefault(("accepted", pid), []).append({
                    "frame": fi,
                    "identity": group[0].get("predicted_identity"),
                    "faces": [_face(r, track_map) for r in group],
                })
        for pid, group in best.items():
            # Latent only when it is not already an accepted collision for the same identity.
            if len(group) >= 2 and len(accepted.get(pid, [])) < 2:
                frames_latent.add(fi)
                hits.setdefault(("latent", pid), []).append({
                    "frame": fi,
                    "identity": next((r.get("predicted_identity") for r in group
                                      if r.get("predicted_person_id") is not None), None),
                    "faces": [_face(r, track_map) for r in group],
                })

    episodes = []
    for (kind, pid), frames in sorted(hits.items(), key=lambda kv: (kv[0][0], kv[0][1])):
        frames.sort(key=lambda f: f["frame"])
        for run in _episodes(frames):
            dists = []
            tracks, face_ids = set(), set()
            for f in run:
                vals = sorted(x["distance"] for x in f["faces"] if x["distance"] is not None)
                if len(vals) >= 2:
                    dists.append(vals[1] - vals[0])   # margin between the two closest matches
                for x in f["faces"]:
                    face_ids.add(x["face_id"])
                    if x["track_id"] is not None:
                        tracks.add(x["track_id"])
            episodes.append({
                "kind": kind,
                "person_id": pid,
                "identity": next((f["identity"] for f in run if f["identity"]), None),
                "n_frames": len(run),
                "first_frame": run[0]["frame"],
                "last_frame": run[-1]["frame"],
                "max_simultaneous": max(len(f["faces"]) for f in run),
                "track_ids": sorted(tracks),
                "face_ids": sorted(face_ids),
                "median_margin": (sorted(dists)[len(dists) // 2] if dists else None),
                "frames": run,
            })

    episodes.sort(key=lambda e: (e["kind"] != "accepted", -e["n_frames"]))
    return {
        "session_id": session_dir.name,
        "threshold": threshold,
        "n_frames": len(by_frame),
        "n_frames_accepted_collision": len(frames_accepted),
        "n_frames_latent_collision": len(frames_latent),
        "n_episodes": len(episodes),
        "episodes": episodes,
    }


def summarize(reports: List[dict]) -> dict:
    """Campaign-level roll-up: one row per session that collided, plus the totals."""
    rows = []
    for rep in reports:
        if rep["n_frames_accepted_collision"] == 0 and rep["n_frames_latent_collision"] == 0:
            continue
        top = next((e for e in rep["episodes"] if e["kind"] == "accepted"), None)
        rows.append({
            "session_id": rep["session_id"],
            "n_frames": rep["n_frames"],
            "frames_accepted": rep["n_frames_accepted_collision"],
            "frames_latent": rep["n_frames_latent_collision"],
            "share_accepted": (round(rep["n_frames_accepted_collision"] / float(rep["n_frames"]), 4)
                               if rep["n_frames"] else None),
            "identity": top["identity"] if top else None,
            "max_simultaneous": top["max_simultaneous"] if top else None,
            "median_margin": top["median_margin"] if top else None,
        })
    rows.sort(key=lambda r: -(r["frames_accepted"] or 0))
    return {
        "n_sessions_with_collisions": len(rows),
        "frames_accepted_total": sum(r["frames_accepted"] for r in rows),
        "frames_latent_total": sum(r["frames_latent"] for r in rows),
        "sessions": rows,
    }


def collisions_csv(reports: List[dict]) -> str:
    """One row per colliding frame — the table behind the figure's caption."""
    head = ("session_id,kind,frame,identity,person_id,n_faces,"
            "face_id,track_id,distance,top,right,bottom,left\n")
    out = [head]
    for rep in reports:
        for ep in rep["episodes"]:
            for fr in ep["frames"]:
                for fa in fr["faces"]:
                    bbox = fa.get("bbox") or [None] * 4
                    out.append("{},{},{},{},{},{},{},{},{},{},{},{},{}\n".format(
                        rep["session_id"], ep["kind"], fr["frame"],
                        (ep["identity"] or ""), ep["person_id"], len(fr["faces"]),
                        fa["face_id"], "" if fa["track_id"] is None else fa["track_id"],
                        "" if fa["distance"] is None else round(fa["distance"], 6),
                        bbox[0], bbox[1], bbox[2], bbox[3]))
    return "".join(out)
