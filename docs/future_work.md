# Future Work

Items 1–4 each start from a gap we measured in this project; item 5 is a new direction. None of them is implemented.

## 1. Longer Recordings to Test the Full 10 s Watch

**Gap.** The state machine waits 10 s after a candidate before it alerts. UR Fall clips are 1.8–13.3 s long, and fall clips average 3.3 s, shorter than the watch itself. All 34 state-machine alerts in the offline evaluation therefore needed the end-of-clip rule, which holds the last prediction until the watch would end ([`alert_logic.md`](alert_logic.md)). The offline numbers test the recovery cancel, but not:
- whether the person really stays down for the whole watch;
- whether the end-of-watch vote holds up on real footage.

**Next step.** Use continuous recordings of several minutes that contain a fall with no recovery, a fall with recovery, and long stretches of normal activity. Measure:
- false alerts per hour of normal activity;
- the time from fall to alert;
- how often a real recovery cancels the watch in time.

Such recordings can be made with volunteers and consent, or taken from a dataset with longer clips. The watch length (10 s) and the `elderly` setting (6 s) should then be chosen from those measurements, not by hand.

## 2. Use the Motion Before an Event to Separate Lying Down from Falling

**Gap.** Lying down on purpose is the main remaining false alarm. In a 1-second skeleton window, lying on a bed or the floor looks like the end of a fall:
- **UP-Fall:** its lying-down activity is called a fall in 96% of windows, and it makes up about 83% of the UP-Fall model's false-alarm windows ([`upfall_loso.md`](upfall_loso.md)).
- **UR Fall:** after the CLIP check, the remaining false alerts are people sitting still or lying on a low bed.

**Next step.** When a candidate opens, look back over the 3–10 s before it, not only at the current window:
- how fast and how smoothly the hips went down;
- whether the person sat first and then lay back;
- whether the descent was controlled or a short uncontrolled drop.

This could be a second-stage classifier over the sequence of window features around the candidate. The ablation already hints that more context helps: 2 s windows raised F1 from 0.625 to 0.687 ([`ablation.md`](ablation.md)). The scheme needs per-event labels and longer clips (item 1). It must also be judged on falls, so that it does not learn to dismiss slow falls.

## 3. Crop CLIP's Input to the Pose Bounding Box

**Gap.** CLIP sees the whole 640 × 480 frame shrunk to 224 × 224. A person lying at the bottom edge of the room then covers only a few image patches, and "an empty room" wins:
- **True falls:** 11 of the 27 true-fall alerts got that answer.
- **False alerts:** 4 of the remaining false alerts (people sitting still or on a low bed) got it too ([`alert_logic.md`](alert_logic.md)).

The current rule ignores "an empty room", so these alerts stand. CLIP can only veto an alert when it actually recognises the scene.

**Next step.**
- Crop the frame to the MediaPipe pose bounding box plus a margin before CLIP, so the person fills the image.
- Add the prompt "a person sitting on a chair or couch", since sitting still is the most common remaining false alert.
- Re-run the same CLIP evaluation (`src/clip_verify.py`) to check that cropping does not make CLIP veto true falls.

## 4. Data from Elderly People

**Gap.** Both datasets are falls acted out by young, healthy volunteers. Older adults move more slowly, may use walking aids, and fall in different ways. Nothing in this project has been validated on them, including the `elderly` sensitivity setting, which is a settings choice rather than a validated threshold ([`app.md`](app.md)).

**Next step.** Two options, each with real constraints:
- **Real-world recordings in a care setting.** This needs a partner facility, informed consent and ethics review. Real falls are rare, so most of the data will be normal activity. That is still the right data for measuring false alerts per day.
- **Supervised simulated falls by older volunteers.** These need safety measures such as mats and spotters. They tell us how well the pose model and the features handle older bodies and walking aids.

Results should be reported separately per age group, together with the per-subject spread, as the UP-Fall leave-one-subject-out evaluation already does.

## 5. Baby Fall Prediction (Needs a Data Audit First)

**Idea.** Warn caregivers when an infant or toddler is about to fall, for example rolling toward the edge of a bed or changing table, or climbing furniture.

**Why it cannot start with modelling:**
- **No labelled data that we know of.** There is no public, labelled dataset of infant or toddler falls. Infant pose datasets exist, but they label body keypoints, not falls or near-falls. Without labelled examples, nothing can be trained or evaluated honestly.
- **The pose model is unchecked on infants.** MediaPipe Pose was built for adult bodies, and infants have very different proportions. How often it finds an infant's pose, and how accurately, has to be measured before any feature built on it can be trusted.
- **The core signal does not carry over.** This project asks "did the person go down and stay down?". A baby lying on the floor is normal, so the state machine's core idea fails, and the task has to become *prediction* before the fall.
- **The current features do not anticipate falls.** Our window classifier recalls only 0.531 of the pre-fall walking windows ([`error_analysis.md`](error_analysis.md)).
- **Consent and privacy are stricter** for recording children.

**A data audit would answer, before any code is written:**
- What footage exists, under what licence and consent?
- Does the pose model work on infants?
- What counts as a "near-fall" event, and can annotators agree on it?
- How many events would be needed to measure recall with useful precision?
