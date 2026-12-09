# AI attribution: Initial implementation generated with Claude Code.
# Later changes by Jeremy Shi: cancelled/expired candidates are counted during
# the single replay pass, without a second full replay. See ATTRIBUTION.md.
"""Step 3D Part B: event-level evaluation of alerts on all 70 UR Fall sequences.

Three alert rules on the same per-window predictions:
  naive              every fall window (p_fall >= 0.5) is an alert
  state_machine      alerts from src/alert_logic.py (candidate -> 10 s watch -> vote)
  state_machine_clip a state-machine alert is vetoed only if CLIP's top prompt on the
                     final-watch frame is positive counter-evidence ("lying on a bed" or
                     "standing or walking indoors"); "an empty room" keeps the alert
                     (src/clip_verify.py)
An ablation row keeps the first rule (alert stands only if CLIP's top prompt is
"a person lying on the floor"), which also vetoed on "an empty room".

Window predictions are the tuned MLP's OUT-OF-FOLD predictions from Step 3C
(results/winner_oof_predictions.csv): every window is scored by a model that never
saw its sequence. models/best_model.joblib was fit on all UR Fall windows, so
running it here would score its own training data. Nothing is retrained.

Fall onset for alert delays comes from UR Fall's per-frame annotation (first
"falling" frame), used only for timing.

Example:
    python src/evaluate_events.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

import alert_logic as al
from clip_verify import CENTER, FLOOR, MODEL_ID, VETO_PROMPTS, classify, frame_path, vetoes
from error_analysis import load_phases

ROOT = Path(__file__).resolve().parent.parent
FPS, WINDOW = 30, 30


def timelines():
    """Per sequence: window start frames, decision times and p_fall (None where no pose)."""
    windows = pd.read_csv(ROOT / "data" / "processed" / "windows.csv")
    windows = windows[windows["dataset"] == "urfall"][["trial_id", "window_idx", "start_frame", "label"]]
    oof = pd.read_csv(ROOT / "results" / "winner_oof_predictions.csv")[["trial_id", "window_idx", "prob_fall"]]
    df = windows.merge(oof, on=["trial_id", "window_idx"], how="left").sort_values(["trial_id", "window_idx"])
    frames = {json.loads(p.read_text())["sequence"]: json.loads(p.read_text())["frames"]
              for p in (ROOT / "data" / "pose" / "urfall").glob("*.done")}
    out = {}
    for seq, g in df.groupby("trial_id"):
        out[seq] = {"label": int(g["label"].iloc[0]), "frames": frames[seq],
                    "start": g["start_frame"].tolist(),
                    "times": ((g["start_frame"] + WINDOW) / FPS).tolist(),  # prediction available at window end
                    "probs": [None if np.isnan(p) else float(p) for p in g["prob_fall"]]}
    return out


def fall_onsets():
    phase = load_phases()
    onset = {}
    for (seq, frame), p in phase.items():
        if p == 0:
            onset[seq] = min(onset.get(seq, 1e9), (frame - 1) / FPS)
    return onset


def final_watch_frame(tl, ev):
    """Center frame of the window that decided the alert; the clip's last frame if the watch ran past the end."""
    if ev.end_idx < len(tl["start"]):
        return tl["start"][ev.end_idx] + CENTER
    return tl["frames"] - 1


def summarize(per_seq, onsets):
    falls = {s: v for s, v in per_seq.items() if v["label"] == 1}
    adl = {s: v for s, v in per_seq.items() if v["label"] == 0}
    delays = {s: round(v["alert_times"][0] - onsets[s.replace("-cam0-rgb", "")], 2)
              for s, v in falls.items() if v["alert_times"]}
    d = np.array(list(delays.values()))
    return {
        "fall_sequences_detected": sum(bool(v["alert_times"]) for v in falls.values()),
        "fall_sequences": len(falls),
        "event_detection_rate": round(sum(bool(v["alert_times"]) for v in falls.values()) / len(falls), 4),
        "adl_sequences_with_false_alert": sum(bool(v["alert_times"]) for v in adl.values()),
        "adl_sequences": len(adl),
        "total_false_alerts": sum(len(v["alert_times"]) for v in adl.values()),
        "fall_alert_delay_s": {"median": round(float(np.median(d)), 2) if len(d) else None,
                               "min": round(float(d.min()), 2) if len(d) else None,
                               "max": round(float(d.max()), 2) if len(d) else None,
                               "alerts_before_fall_onset": int((d < 0).sum())},
        "missed_fall_sequences": sorted(s for s, v in falls.items() if not v["alert_times"]),
        "adl_sequences_alerted": {s: len(v["alert_times"]) for s, v in sorted(adl.items()) if v["alert_times"]},
        "first_alert_delay_per_fall_sequence_s": delays,
    }


def main():
    tls, onsets = timelines(), fall_onsets()

    naive = {}
    for seq, tl in tls.items():
        times = [t for t, p in zip(tl["times"], tl["probs"]) if p is not None and p >= al.FALL_THRESHOLD]
        naive[seq] = {"label": tl["label"], "alert_times": times}

    sm, smc, floor_rule, alert_log = {}, {}, {}, []
    cancelled_or_expired = 0
    for seq, tl in tls.items():
        _, events = al.run(tl["probs"], tl["times"])
        cancelled_or_expired += sum(e.outcome in ("cancelled", "expired") for e in events)
        alerts = [e for e in events if e.outcome == "alert"]
        sm[seq] = {"label": tl["label"], "alert_times": [e.end_time_s for e in alerts]}
        frames = [final_watch_frame(tl, e) for e in alerts]
        verdicts = classify([frame_path(seq, f) for f in frames]) if alerts else []
        smc[seq] = {"label": tl["label"], "alert_times": [e.end_time_s for e, v in zip(alerts, verdicts)
                                                          if not vetoes(v)]}
        floor_rule[seq] = {"label": tl["label"], "alert_times": [e.end_time_s for e, v in zip(alerts, verdicts)
                                                                 if v["top"] == FLOOR]}
        for e, f, v in zip(alerts, frames, verdicts):
            alert_log.append({"sequence": seq, "label": "fall" if tl["label"] else "ADL",
                              "candidate_time_s": e.candidate_time_s, "alert_time_s": e.end_time_s,
                              "extrapolated_past_clip_end": e.extrapolated, "vote": e.vote,
                              "final_watch_frame": f, "clip_top": v["top"],
                              "clip_p_floor": v[FLOOR], "kept_after_clip": not vetoes(v),
                              "kept_by_old_floor_rule": v["top"] == FLOOR})

    rows = {"naive": summarize(naive, onsets), "state_machine": summarize(sm, onsets),
            "state_machine_clip": summarize(smc, onsets)}
    rows["naive"]["note"] = "every fall window counts as one alert"
    sm_alerts = [a for a in alert_log]
    rows["state_machine"]["alerts_needing_end_of_clip_extrapolation"] = sum(a["extrapolated_past_clip_end"]
                                                                          for a in sm_alerts)
    rows["state_machine"]["candidates_cancelled_or_expired"] = cancelled_or_expired
    rows["state_machine_clip"]["alerts_vetoed_by_clip"] = {
        "fall": sum(not a["kept_after_clip"] for a in alert_log if a["label"] == "fall"),
        "ADL": sum(not a["kept_after_clip"] for a in alert_log if a["label"] == "ADL")}

    # Ablation of the veto rule: the first version required CLIP's top prompt to be "lying on the floor",
    # so "an empty room" (CLIP not seeing a small person) also vetoed alerts.
    ablation = summarize(floor_rule, onsets)
    ablation["rule"] = "alert stands only if CLIP's top prompt is 'a person lying on the floor' (vetoes on uncertainty)"
    ablation["alerts_vetoed_by_clip"] = {
        "fall": sum(not a["kept_by_old_floor_rule"] for a in alert_log if a["label"] == "fall"),
        "ADL": sum(not a["kept_by_old_floor_rule"] for a in alert_log if a["label"] == "ADL")}

    out = {
        "predictions": "tuned PyTorch MLP, out-of-fold window predictions (results/winner_oof_predictions.csv); "
                       "windows with no pose have no prediction",
        "state_machine": {"FALL_THRESHOLD": al.FALL_THRESHOLD, "WATCH_WINDOWS": al.WATCH_WINDOWS,
                          "STRIDE_S": al.STRIDE_S, "VOTE_WINDOWS": al.VOTE_WINDOWS,
                          "VOTE_MIN_FALL": al.VOTE_MIN_FALL, "RECOVERY_WINDOWS": al.RECOVERY_WINDOWS,
                          "END_OF_CLIP_POLICY": al.END_OF_CLIP_POLICY},
        "clip": {"model": MODEL_ID, "veto_prompts": list(VETO_PROMPTS),
                 "rule": "veto only on positive counter-evidence; 'an empty room' never vetoes",
                 "frame": "center of the window that decided the alert; clip's last frame if the watch ran "
                          "past the end of the clip"},
        "alert_delay": "first alert time minus fall onset (first frame UR Fall annotates as 'falling'); "
                       "negative = alert before the fall began",
        "headline_adl_false_alert_sequences": {k: rows[k]["adl_sequences_with_false_alert"] for k in rows},
        "methods": rows,
        "ablation_veto_rule_floor_required": ablation,
        "state_machine_alerts": alert_log,
    }
    (ROOT / "results" / "event_eval.json").write_text(json.dumps(out, indent=2) + "\n")
    print(f"{'method':20s} {'falls detected':>15s} {'ADL seq w/ alert':>17s} {'false alerts':>13s} {'median delay':>13s}")
    for k, r in rows.items():
        print(f"{k:20s} {r['fall_sequences_detected']:>9d} / 30 {r['adl_sequences_with_false_alert']:>11d} / 40 "
              f"{r['total_false_alerts']:>13d} {str(r['fall_alert_delay_s']['median']):>13s}")


if __name__ == "__main__":
    main()
