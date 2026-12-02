"""Impostor-pair analysis: can a threshold tell an enrolled subject from a look-alike?

Built for identical twins (one enrolled, one not), but defined generically: for every enrolled
identity X that two faces share in the same frame of a group session —

* **genuine (group)** — frames of the track that *is* X;
* **impostor** — frames of the track that is *not* X but whose best match is X;
* **reference** — X's own **single crossings** in the same profile, where the ground truth is
  certain. This is the operating condition that matters: a threshold that rejects the impostor
  standing still but also rejects X walking through has solved nothing.

For each: median, quartiles, minimum, share under the operating threshold; then a threshold sweep
with the price paid on X's crossings, per frame and **per event** (majority, like the metrics).

Which track is X comes from the review labels. Until they exist the analysis falls back to a
**provisional** hypothesis — the track closer to X's template is X — and says so; the conclusion is
checked under both assignments.

Pure analysis: reads the JSONL and the review stores, writes nothing, touches no metric.
"""
import json
import math
from pathlib import Path
from typing import Dict, List, Optional

from core.collisions import session_collisions
from core.review_tracks import det_key, reconstruct, session_labels

_GRID = [round(0.30 + 0.01 * i, 2) for i in range(31)]  # 0.30 … 0.60


def _read(path: Path) -> List[dict]:
    out = []
    if path.is_file():
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    try:
                        out.append(json.loads(line))
                    except ValueError:
                        continue
    return out


def _dist_to(rec: dict, pid: int) -> Optional[float]:
    for cand_pid, dist in rec.get("candidates") or []:
        if cand_pid == pid:
            return float(dist)
    return None


def _accepted_as(rec: dict, pid: int, t: float) -> bool:
    """What the live system would do at threshold t: rank-1 match is `pid` and closer than t."""
    cands = rec.get("candidates") or []
    return bool(cands) and cands[0][0] == pid and float(cands[0][1]) < t


def _quantile(values: List[float], p: float) -> Optional[float]:
    v = sorted(values)
    if not v:
        return None
    k = (len(v) - 1) * p
    lo = int(k)
    hi = min(lo + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (k - lo)


def describe(values: List[float], threshold: float) -> Optional[dict]:
    if not values:
        return None
    return {
        "n": len(values),
        "min": round(min(values), 4), "q1": round(_quantile(values, 0.25), 4),
        "median": round(_quantile(values, 0.5), 4), "q3": round(_quantile(values, 0.75), 4),
        "max": round(max(values), 4),
        "share_under_threshold": round(sum(1 for x in values if x < threshold) / float(len(values)), 4),
    }


def _threshold(session_dir: Path, default: float = 0.5) -> float:
    try:
        return float(json.loads((session_dir / "session.json").read_text(encoding="utf-8"))
                     .get("threshold") or default)
    except Exception:
        return default


def _n_declared(session_dir: Path) -> int:
    try:
        meta = json.loads((session_dir / "session.json").read_text(encoding="utf-8"))
        return len(meta.get("subjects_full") or [])
    except Exception:
        return 0


def _reference_events(crossings: List[dict], pid: int) -> List[List[dict]]:
    """X's single crossings as events. Only frames with exactly one face are kept: in a frame with
    two faces the run's ground truth is stamped on both, so which one is X is not known."""
    events = []
    for s in crossings:
        dets = _read(Path(s["dir"]) / "detections.jsonl")
        per_frame: Dict[int, int] = {}
        for d in dets:
            per_frame[int(d["frame_index"])] = per_frame.get(int(d["frame_index"]), 0) + 1
        ev = [d for d in dets
              if d.get("true_person_id") == pid and per_frame[int(d["frame_index"])] == 1]
        if ev:
            events.append(ev)
    return events


def _pair_for(session_dir: Path, folder: str, sid: str, pid: int,
              root: Optional[Path]) -> Optional[dict]:
    """The genuine and impostor tracks for identity `pid` in one group session."""
    res = reconstruct(session_dir, _threshold(session_dir))
    sound = [t for t in res["tracks"] if not t["ambiguous"]]
    if len(sound) < 2:
        return None
    dets = {(int(d["frame_index"]), int(d["face_id"]), str(d.get("camera_id"))): d
            for d in _read(session_dir / "detections.jsonl")}

    def frames(t):
        return [dets[(f, i, t["camera_id"])] for f, i in t["dets"] if (f, i, t["camera_id"]) in dets]

    labels = session_labels(folder, sid, root)

    def labelled_truth(t):
        votes: Dict[str, int] = {}
        for f, i in t["dets"]:
            lab = labels.get(det_key(t["camera_id"], f, i))
            if lab:
                k = "non_mate" if lab.get("non_mate") else str(lab.get("true_person_id"))
                votes[k] = votes.get(k, 0) + 1
        return max(votes, key=votes.get) if votes else None

    def best_is(t, p):
        hits = sum(1 for d in frames(t) if (d.get("candidates") or [[None]])[0][0] == p)
        return hits * 2 > len(t["dets"])

    genuine = [t for t in sound if labelled_truth(t) == str(pid)]
    impostor = [t for t in sound if labelled_truth(t) not in (None, str(pid)) and best_is(t, pid)]
    if genuine and impostor:
        mode = "etichette di revisione"
        # Several non-mates may have X as best match (a stranger at 0.93 does too): the impostor
        # that matters is the CLOSEST one to X's template, not the longest track.
        def med_to(t):
            vals = [x for x in (_dist_to(d, pid) for d in frames(t)) if x is not None]
            return _quantile(vals, 0.5) if vals else 9.0
        g = max(genuine, key=lambda t: t["n"])
        imp = min(impostor, key=med_to)
    else:
        # Provisional: the two sound tracks most often matched to pid; the closer one is pid.
        ranked = sorted(sound, key=lambda t: -sum(1 for d in frames(t)
                                                   if (d.get("candidates") or [[None]])[0][0] == pid))
        two = ranked[:2]
        if len(two) < 2:
            return None
        med = lambda t: _quantile([x for x in (_dist_to(d, pid) for d in frames(t)) if x is not None], .5) or 9
        g, imp = sorted(two, key=med)
        mode = "provvisoria (ipotesi per distanza: la traccia più vicina è l'iscritto)"
    return {"mode": mode, "genuine_track": g["track_id"], "impostor_track": imp["track_id"],
            "genuine": frames(g), "impostor": frames(imp)}


def _sweep(pid: int, genuine: List[dict], impostor: List[dict], ref_events: List[List[dict]],
           points: List[float]) -> List[dict]:
    ref_frames = [d for ev in ref_events for d in ev]
    rows = []
    for t in sorted(set(round(x, 4) for x in points)):
        def share(frames):
            return round(sum(1 for d in frames if _accepted_as(d, pid, t)) / float(len(frames)), 4) \
                if frames else None
        correct = sum(1 for ev in ref_events
                      if sum(1 for d in ev if _accepted_as(d, pid, t)) * 2 > len(ev))
        rows.append({
            "threshold": t,
            "impostor_accepted": share(impostor),
            "genuine_group_accepted": share(genuine),
            "reference_frames_accepted": share(ref_frames),
            "reference_events_correct": correct,
            "reference_events": len(ref_events),
            "reference_fnir_events": (round(1 - correct / float(len(ref_events)), 4)
                                      if ref_events else None),
        })
    return rows


def _operation_verdict(op: Optional[dict], strict: Optional[dict]) -> str:
    """What rejecting the impostor costs on the enrolled subject's own crossings, in plain words."""
    if not op or not strict:
        return "non valutabile"
    n = op["reference_events"]
    a, b = op["reference_events_correct"], strict["reference_events_correct"]
    if not n:
        return "non valutabile: nessun attraversamento singolo dell'iscritto"
    if a == 0:
        return ("non valutabile: l'iscritto non è riconosciuto in nessuno dei suoi {} attraversamenti "
                "nemmeno alla soglia operativa").format(n)
    if b < a:
        return ("no: respingere il sosia porta gli attraversamenti riconosciuti da {}/{} a {}/{}"
                .format(a, n, b, n))
    return ("nessun costo sugli attraversamenti ({}/{} riconosciuti in entrambi i casi), ma con FNIR "
            "per evento già al {:.0f}%".format(a, n, 100.0 * (1 - a / float(n))))


def analyse(folder: str, included: List[dict], root: Optional[Path] = None) -> dict:
    """One block per (profile, group session, colliding identity)."""
    out = []
    for s in sorted(included, key=lambda s: s["session_id"]):
        sd = Path(s["dir"])
        meta = {}
        try:
            meta = json.loads((sd / "session.json").read_text(encoding="utf-8"))
        except Exception:
            pass
        if len(meta.get("subjects_full") or []) < 2:
            continue
        rep = session_collisions(sd)
        ids = sorted({e["person_id"] for e in rep["episodes"] if e["kind"] == "accepted"})
        if not ids:
            continue
        thr = _threshold(sd)
        profile = s.get("profile") or "standard"
        # Reference = single crossings only: ONE declared subject. A multi-subject session typed
        # "crossing" stamps the run's GT on every face, so it cannot vouch for anyone.
        crossings = [c for c in included
                     if (c.get("profile") or "standard") == profile
                     and (c.get("session_type") or "crossing") == "crossing"
                     and c["session_id"] != s["session_id"]
                     and _n_declared(Path(c["dir"])) == 1]
        for pid in ids:
            pair = _pair_for(sd, folder, s["session_id"], pid, root)
            if pair is None:
                continue
            ref = _reference_events(crossings, pid)
            g = [x for x in (_dist_to(d, pid) for d in pair["genuine"]) if x is not None]
            i = [x for x in (_dist_to(d, pid) for d in pair["impostor"]) if x is not None]
            r = [x for x in (_dist_to(d, pid) for ev in ref for d in ev) if x is not None]
            # Truncated, not rounded: rounding up could leave the closest impostor frame accepted.
            t_min = math.floor(min(i) * 1e4) / 1e4 if i else None
            t_5 = _quantile(i, 0.05) if i else None
            key = [thr] + [x for x in (t_5, t_min) if x is not None]
            sweep = _sweep(pid, pair["genuine"], pair["impostor"], ref, key + _GRID)
            at = {row["threshold"]: row for row in sweep}
            op = at.get(round(thr, 4))
            strict = at.get(round(t_min, 4)) if t_min is not None else None
            # The same verdict with the twins swapped: the impostor would be the closer one.
            swapped_min = min(g) if g else None
            out.append({
                "session_id": s["session_id"], "profile": profile, "person_id": pid,
                "threshold": thr, "assignment": pair["mode"],
                "genuine_track": pair["genuine_track"], "impostor_track": pair["impostor_track"],
                "genuine_group": describe(g, thr), "impostor": describe(i, thr),
                "reference_crossings": describe(r, thr),
                "reference_events": len(ref),
                "threshold_rejecting_impostor_5pct": round(t_5, 4) if t_5 is not None else None,
                "threshold_rejecting_impostor_all": round(t_min, 4) if t_min is not None else None,
                "at_operating_threshold": op,
                "at_impostor_always_rejected": strict,
                "separable_in_group": bool(strict and (strict["genuine_group_accepted"] or 0) >= 0.95),
                "operation_verdict": _operation_verdict(op, strict),
                "if_swapped_threshold_rejecting_impostor_all": (round(swapped_min, 4)
                                                                if swapped_min is not None else None),
                "sweep": sweep,
            })
    return {"pairs": out}


def report_lines(result: dict) -> List[str]:
    """REPORT.md section."""
    pairs = result.get("pairs") or []
    if not pairs:
        return []
    pct = lambda v: "{:.0f}%".format(100.0 * v) if isinstance(v, float) else "n/d"
    lines = ["", "## Coppie iscritto / sosia (gemelli): la soglia può separarli?", "",
             "Distanza coseno dal template dell'iscritto. *Riferimento* = gli attraversamenti "
             "singoli dello stesso iscritto nello stesso profilo, dove la verità a terra è certa: "
             "una soglia che respinge il sosia fermo ma respinge anche l'iscritto mentre cammina "
             "non ha risolto nulla.", ""]
    for p in pairs:
        g, i, r = p["genuine_group"] or {}, p["impostor"] or {}, p["reference_crossings"] or {}
        lines += ["**{}** — {} · assegnazione: {}".format(p["session_id"], p["profile"], p["assignment"]),
                  "",
                  "| | n | min | Q1 | mediana | Q3 | sotto soglia {:.2f} |".format(p["threshold"]),
                  "| --- | --- | --- | --- | --- | --- | --- |"]
        for lab, d in (("iscritto (gruppo)", g), ("sosia (gruppo)", i), ("iscritto che attraversa", r)):
            lines.append("| {} | {} | {} | {} | {} | {} | {} |".format(
                lab, d.get("n"), d.get("min"), d.get("q1"), d.get("median"), d.get("q3"),
                pct(d.get("share_under_threshold"))))
        lines += ["", "| soglia | sosia accettato | iscritto nel gruppo | attraversamenti: eventi corretti |",
                  "| --- | --- | --- | --- |"]
        for lab, row in (("operativa", p["at_operating_threshold"]),
                         ("sosia sempre respinto", p["at_impostor_always_rejected"])):
            if row:
                lines.append("| {:.3f} ({}) | {} | {} | {}/{} |".format(
                    row["threshold"], lab, pct(row["impostor_accepted"]),
                    pct(row["genuine_group_accepted"]), row["reference_events_correct"],
                    row["reference_events"]))
        lines += ["", "Separabile dentro la sessione di gruppo: **{}**. In esercizio: **{}**.".format(
            "sì" if p["separable_in_group"] else "no", p["operation_verdict"]), ""]
    return lines
