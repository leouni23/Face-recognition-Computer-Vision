#!/usr/bin/env python3
"""Extract the frames where one identity was assigned to two faces at once — the paper figure.

Two versions of every frame are written:

* `*_annotato.png` — the recorded frame exactly as it was, boxes and labels already burnt in by
  the live overlay. This is what the operator saw, and that is the figure for the paper.
* `*_verifica.png` — the same frame with the boxes **redrawn from the JSONL records** in the
  convention the records actually use, `(top, right, bottom, left)`. A redrawn box landing on
  the burnt-in one proves the numbers in the caption describe the faces in the picture. It is
  not a clean frame: the system never stored raw images (data-minimisation by design), so the
  only footage that exists is the annotated one.

Nothing is written into the experiment tree: the output folder is passed in (it defaults to the
export area), and the session is only ever read.

    python3 scripts/export_collision_figure.py --session <session_id> [--max 8] [--out DIR]
"""
import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2  # noqa: E402

from core.collisions import session_collisions  # noqa: E402
from core.review import review_root  # noqa: E402
from core.review_tracks import track_map  # noqa: E402

_COLL = (0, 0, 255)      # BGR: the colliding faces, drawn in red
_OTHER = (160, 160, 160)


def _find_session(session_id, root):
    for cand in (root / session_id, ):
        if cand.is_dir():
            return cand
    for group in sorted(p for p in root.iterdir() if p.is_dir()):
        cand = group / session_id
        if cand.is_dir():
            return cand
    return None


def _segment_for(session_dir, camera_id, frame_index):
    """(video file, position inside it) for a global frame index, via video/segments.json."""
    seg_file = session_dir / "video" / "segments.json"
    if not seg_file.is_file():
        return None, None
    try:
        segs = json.loads(seg_file.read_text(encoding="utf-8")).get(str(camera_id)) or []
    except Exception:
        return None, None
    for s in segs:
        if s["first_frame"] <= frame_index <= s["last_frame"]:
            return session_dir / "video" / s["file"], frame_index - s["first_frame"]
    return None, None


def _draw(img, faces, threshold):
    for fa in faces:
        bbox = fa.get("bbox")
        if not bbox:
            continue
        top, right, bottom, left = bbox            # the convention the records use
        colliding = fa.get("_colliding", True)
        color = _COLL if colliding else _OTHER
        cv2.rectangle(img, (left, top), (right, bottom), color, 2)
        dist = fa.get("distance")
        label = "{} d={:.3f}".format(fa.get("predicted_identity") or "?", dist) \
            if isinstance(dist, float) else (fa.get("predicted_identity") or "?")
        cv2.putText(img, label, (left, max(14, top - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    return img


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session", required=True, help="session_id da estrarre")
    ap.add_argument("--root", default=None, help="root di revisione (default: quella configurata)")
    ap.add_argument("--out", default=None, help="cartella di output")
    ap.add_argument("--max", type=int, default=8, help="quanti fotogrammi estrarre (default 8)")
    ap.add_argument("--kind", default="accepted", choices=("accepted", "latent", "all"))
    args = ap.parse_args()

    root = Path(args.root) if args.root else review_root()
    session_dir = _find_session(args.session, root)
    if session_dir is None:
        print("Sessione non trovata sotto {}".format(root))
        return 2

    folder = session_dir.parent.name if (session_dir.parent / "campaign.json").is_file() else None
    tmap = track_map(folder, args.session, root=root) if folder else {}
    report = session_collisions(session_dir, track_map=tmap or None)

    rows = []
    for ep in report["episodes"]:
        if args.kind != "all" and ep["kind"] != args.kind:
            continue
        for fr in ep["frames"]:
            dists = sorted(f["distance"] for f in fr["faces"] if f["distance"] is not None)
            rows.append((dists[1] - dists[0] if len(dists) >= 2 else 1e9, ep, fr))
    if not rows:
        print("Nessuna collisione '{}' in {}".format(args.kind, args.session))
        return 1
    # Il margine piccolo è il caso più netto: i due volti sono indistinguibili per il sistema.
    rows.sort(key=lambda r: r[0])
    chosen = rows[:args.max]

    out_dir = Path(args.out) if args.out else (root / "export" / "figure_collisioni" / args.session)
    out_dir.mkdir(parents=True, exist_ok=True)

    dets_by_frame = {}
    with (session_dir / "detections.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rec = json.loads(line)
                dets_by_frame.setdefault(int(rec["frame_index"]), []).append(rec)

    written = []
    for margin, ep, fr in chosen:
        cam = next((f for f in ep["frames"] if f is fr), fr)
        camera_id = report.get("camera_id") or _camera_of(dets_by_frame, fr["frame"])
        path, pos = _segment_for(session_dir, camera_id, fr["frame"])
        if path is None or not path.is_file():
            print("  frame {}: nessun video".format(fr["frame"]))
            continue
        cap = cv2.VideoCapture(str(path))
        cap.set(cv2.CAP_PROP_POS_FRAMES, pos)
        ok, img = cap.read()
        cap.release()
        if not ok:
            print("  frame {}: lettura fallita".format(fr["frame"]))
            continue
        stem = "{}_f{:05d}_{}".format(args.session[:30], fr["frame"], ep["kind"])
        cv2.imwrite(str(out_dir / (stem + "_annotato.png")), img)

        colliding = {f["face_id"] for f in fr["faces"]}
        faces = []
        for rec in dets_by_frame.get(fr["frame"], []):
            faces.append({"bbox": rec.get("bbox"), "distance": rec.get("raw_cosine_distance"),
                          "predicted_identity": rec.get("predicted_identity"),
                          "_colliding": int(rec["face_id"]) in colliding})
        # Seconda lettura dello stesso fotogramma: la prima copia è già stata salvata
        # così com'è, su questa si ridisegna.
        cap = cv2.VideoCapture(str(path))
        cap.set(cv2.CAP_PROP_POS_FRAMES, pos)
        ok, clean = cap.read()
        cap.release()
        if ok:
            cv2.imwrite(str(out_dir / (stem + "_verifica.png")), _draw(clean, faces, report["threshold"]))
        written.append((fr["frame"], ep, margin, cam))

    with (out_dir / "collision_frames.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["frame", "kind", "identity", "person_id", "margin",
                    "face_id", "track_id", "distance", "top", "right", "bottom", "left"])
        for frame_index, ep, margin, fr in written:
            for fa in fr["faces"]:
                bbox = fa.get("bbox") or [None] * 4
                w.writerow([frame_index, ep["kind"], ep.get("identity"), ep["person_id"],
                            round(margin, 6) if margin < 1e8 else "",
                            fa["face_id"], fa.get("track_id"), fa.get("distance"),
                            bbox[0], bbox[1], bbox[2], bbox[3]])

    print("Scritti {} fotogrammi in {}".format(len(written), out_dir))
    return 0


def _camera_of(dets_by_frame, frame_index):
    recs = dets_by_frame.get(frame_index) or []
    return str(recs[0]["camera_id"]) if recs else None


if __name__ == "__main__":
    raise SystemExit(main())
