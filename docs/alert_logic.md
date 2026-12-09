# Alert Logic: State Machine and CLIP Verification

Code: [`src/alert_logic.py`](../src/alert_logic.py) (state machine), [`src/evaluate_events.py`](../src/evaluate_events.py) (event evaluation), [`src/clip_verify.py`](../src/clip_verify.py) (CLIP). Numbers: [`results/event_eval.json`](../results/event_eval.json), [`results/clip_eval.json`](../results/clip_eval.json).

The window classifier answers *"does this 1-second window look like a fall?"*. A caregiver needs *"has someone fallen and stayed down?"*. The error analysis showed why these differ: deliberate sitting and lying, walking toward the camera, and the walk before a fall all produce fall-like windows ([`error_analysis.md`](error_analysis.md)). The alert logic adds time and context on top of the frozen tuned MLP; nothing is retrained.

## State Machine

```mermaid
stateDiagram-v2
    [*] --> NORMAL
    NORMAL --> CANDIDATE: window p_fall ≥ 0.5
    CANDIDATE --> WATCH: next window
    WATCH --> NORMAL: 3 consecutive ADL windows (cancelled, person recovered)
    WATCH --> ALERT: 20 windows (10 s) passed and ≥ 3 of the last 5 predict fall
    WATCH --> NORMAL: 20 windows passed, vote fails (expired)
    ALERT --> NORMAL: 3 consecutive ADL windows (re-armed)
```

Plain text, for viewers without Mermaid:

```
            p_fall >= 0.5                    next window
  NORMAL ─────────────────► CANDIDATE ───────────────────► WATCH (up to 20 windows = 10 s)
    ▲  ▲                                                     │   │   │
    │  │  3 consecutive ADL windows (cancelled)              │   │   │
    │  └─────────────────────────────────────────────────────┘   │   │
    │     watch over, < 3 of last 5 are fall (expired)           │   │
    └────────────────────────────────────────────────────────────┘   │
    ▲     watch over, >= 3 of last 5 are fall                        ▼
    └──────────── 3 consecutive ADL windows (re-armed) ────────── ALERT
```

| Constant (top of `src/alert_logic.py`) | Value | Meaning |
| --- | --- | --- |
| `WINDOW_S`, `STRIDE_S` | 1.0 s, 0.5 s | one prediction per 0.5 s, each covering 1 s of video |
| `FALL_THRESHOLD` | 0.5 | a window with p_fall ≥ 0.5 is a "fall window" |
| `WATCH_WINDOWS` | 20 | watch length after the candidate: 20 × 0.5 s = **10 s** |
| `VOTE_WINDOWS`, `VOTE_MIN_FALL` | 5, 3 | at the end of the watch, **≥ 3 of the last 5** windows must still predict fall |
| `RECOVERY_WINDOWS` | 3 | **3 consecutive ADL windows** (1.5 s) during the watch cancel it; after an alert they re-arm it |
| `END_OF_CLIP_POLICY` | `hold_last` | if the clip ends mid-watch, the last known prediction continues (see below) |

**Design choices:**
- **CANDIDATE** only marks the trigger time; the next window is already part of the watch.
- **One alert per event:** ALERT holds, with no repeat alerts while the person stays down, until they are seen recovering.
- **Windows with no detected pose** have no prediction. They cannot start a candidate, they neither extend nor break a recovery streak, and they count as *not fall* in the final vote, because an alert needs positive evidence.

**End of clip (important on UR Fall).** UR Fall clips are 55–400 frames (1.8–13.3 s); fall clips average 3.3 s, shorter than the 10 s watch itself. When a clip ends during a watch, we assume the person stays as last seen: the last known window prediction is repeated until the watch would end, and the alert time is still candidate + 10 s. **All 34 state-machine alerts on UR Fall needed this extrapolation.** So on this data, the vote at the end of the watch effectively asks "what was the last thing the classifier saw?". The part of the logic that UR Fall really tests is the **recovery cancel** (26 ADL candidates cancelled). A long-recording dataset is needed to test the full 10 s watch.

## Event-Level Evaluation: Offline Replay (UR Fall, 30 fall + 40 ADL clips)

**These are offline-replay results on recorded clips, not measurements of the live app.** The state machine (and CLIP) are replayed over window predictions of the 70 recorded UR Fall clips. Window predictions are the tuned MLP's **out-of-fold** predictions from Step 3C: every window is scored by a model that never saw its clip. `models/best_model.joblib` was fit on all UR Fall windows, so running it here would score its own training data.

| Method (offline replay) | Fall clips with an alert (of 30) | **ADL clips with a false alert (of 40)** | Total false alerts | Median alert delay after fall onset (simulated under the end-of-clip rule) |
| --- | --- | --- | --- | --- |
| Naive: every fall window is an alert | 29 | **27** | 93 | 0.2 s (10 clips alert *before* the fall starts) |
| State machine | 27 | **7** | 7 | 10.2 s (9.1–11.4) |
| State machine + CLIP veto (counter-evidence only) | 27 | **5** | 5 | 10.2 s (9.1–11.4) |

Fall onset is the first frame that UR Fall's own annotation marks as "falling"; it is used only for timing.

**Headline: ADL clips with a false alert fall from 27 to 7 with the state machine** (−74%), and to **5 with the CLIP veto**. Total false alerts drop from 93 to 5. The cost is 2 fall clips (29 → 27), all from the state machine; CLIP loses no falls. The delay of about 10 s is by design: the watch waits to confirm that the person stays down. In this offline replay it is a **simulated delay** — the replayed state machine holds its watch over recorded windows, so 10.2 s is the simulated alert time in the replay under the end-of-clip rule (every UR Fall alert fired after its clip had ended, see above), not a measured end-to-end latency of the live app.

- **Naive is too eager:** 10 of its 29 detected falls alert *before* the fall begins (as early as 2.4 s before), because pre-fall walking windows are sometimes called falls (error-analysis pattern 1).
- **Falls the state machine misses:**
  - `fall-13`: no window is ever called a fall.
  - `fall-03`: two candidates are cancelled by walking windows, and its lying windows are called ADL (the foreshortened backward fall, pattern 2).
  - `fall-01`: the last window, where the lying person is lost by MediaPipe (p_fall 0.01), is ADL. The end-of-clip rule repeats it, which reads as a recovery.
- **The 7 ADL clips that still alert** all end in a still, low or reclining posture that the classifier calls a fall:
  - sitting still on a chair: `adl-07`, `adl-25`, `adl-29`;
  - lying on a low bed: `adl-10`, `adl-11`, `adl-37`;
  - standing (adjusting a picture on the wall): `adl-04`.

  Nothing in the window features tells a bed from the floor. That is the gap CLIP is meant to fill.

## CLIP Verification

`transformers` `CLIPModel` + `CLIPProcessor` (`openai/clip-vit-base-patch32`), zero-shot, softmax over exactly four prompts: "a person lying on the floor", "a person lying on a bed", "a person standing or walking indoors", "an empty room".

### CLIP on the Documented Error Families (center frame of each window)

| Family (source) | Frames | Truth prompt | Top-1 matches truth | What CLIP said |
| --- | --- | --- | --- | --- |
| FP: walking toward camera (pattern 4: `adl-37` 3–9, `adl-36` 4–11, `adl-13` 5–8) | 19 | standing or walking | **0.84** (16/19) | 3 × empty room |
| FP: lying on a bed (pattern 5: `adl-37` 14, 17–21, `adl-36` 14–15) | 8 | lying on a bed | **0.63** (5/8) | 3 × empty room (sit-down and transition frames) |
| FP: getting down to the floor on purpose (pattern 6: `adl-33`, `adl-35`) | 10 | lying on the floor | **0.60** (6/10) | 3 × empty room, 1 × standing |
| TP: true falls, falling phase | 51 | lying on the floor | **0.14** (7/51) | 41 × standing or walking |
| TP: true falls, lying phase | 29 | lying on the floor | **0.79** (23/29) | 5 × empty room |

**Bed vs floor: on all 8 lying-on-bed frames (8/8), CLIP scores "a person lying on a bed" above "a person lying on the floor"**, including the 3 frames where "empty room" was its top answer. CLIP does tell a bed from a floor, which pose features cannot.

Two limits:
- **Mid-fall frames do not look like a person on the floor** (14%), so CLIP must check the *end* of the watch, not the candidate frame. The rule below does exactly that.
- **Deliberate floor-getting is truly a person on the floor**, so CLIP agrees with the false alarm (6/10). Only the motion can separate it from a fall.

### Combined Rule: Veto Only on Positive Counter-Evidence

**Design principle: a verification layer may suppress an alert only on positive counter-evidence, never on uncertainty.** A missed fall can leave someone on the floor for hours, while a false alert costs a caregiver a check. A verifier that cannot see the scene clearly must stay silent, not cancel the alarm.

**Rule:** a state-machine ALERT is vetoed only if CLIP's top prompt on the **final-watch frame** is **"a person lying on a bed"** or **"a person standing or walking indoors"**. If the top prompt is "a person lying on the floor" or **"an empty room"**, the alert stands: "an empty room" means CLIP failed to see the person, not that nobody fell.

The final-watch frame is the center frame of the window that decided the alert, or the clip's last frame when the watch ran past the end of the clip (every UR Fall alert). Code: `VETO_PROMPTS` and `vetoes()` in `src/clip_verify.py`.

**Result:** CLIP vetoes 2 of the 7 ADL alerts and **0 of the 27 true-fall alerts**. ADL clips with a false alert go from 7 to **5**, and fall clips detected stay at **27 / 30**.

| Alert | Final-watch frame shows | CLIP top prompt | Outcome |
| --- | --- | --- | --- |
| `adl-37` | lying on a bed | lying on a bed | **vetoed, correctly** |
| `adl-04` | standing, adjusting a picture | standing or walking | **vetoed, correctly** |
| `adl-07`, `adl-25`, `adl-29` | person sitting still on a chair, small in the frame | an empty room | false alert stays |
| `adl-11` | person lying on a low bed | an empty room | false alert stays |
| `adl-10` | person lying on a low bed | lying on the floor | false alert stays |
| 27 true falls | person on the floor (11 of them small, at or cut off by the bottom edge) | lying on the floor (16), an empty room (11) | **all kept** |

### Ablation of the Veto Rule: Requiring "Lying on the Floor"

The first version of the rule let an alert stand only if CLIP's top prompt was "a person lying on the floor", so it also vetoed on **"an empty room"**:

| CLIP rule | Fall clips with an alert (of 30) | ADL clips with a false alert (of 40) | Total false alerts | Alerts vetoed (fall / ADL) |
| --- | --- | --- | --- | --- |
| Floor required (vetoes on uncertainty) | 16 | 1 | 1 | **11** / 6 |
| **Counter-evidence only (current)** | **27** | 5 | 5 | **0** / 2 |

The floor-required rule looked better on ADL (1 clip vs 5), but **15 of its 17 vetoes were CLIP saying "an empty room" about a person it could not see**: 11 real falls, plus 4 ADL clips (`adl-07`, `adl-11`, `adl-25`, `adl-29`) where it removed the right alert for the wrong reason. At 224 × 224 input with 32-pixel patches, a person lying at the bottom edge of a 640 × 480 room view covers only a few patches, and "an empty room" wins. Treating that blindness as evidence traded 11 missed falls for 4 fewer false alerts, the wrong trade for a fall detector. Only 2 vetoes (bed, standing) were CLIP actually recognising the scene, and those are exactly the vetoes the current rule keeps.

**Future work (documented, not implemented):**
- **Crop to the person:** crop the frame to the MediaPipe pose bounding box (plus margin) before CLIP, so the person fills the image and "an empty room" stops winning on small or edge-of-frame people.
- **Sitting prompt:** add "a person sitting on a chair or couch", since sitting still is the most common remaining false alert (`adl-07`, `adl-25`, `adl-29`).
