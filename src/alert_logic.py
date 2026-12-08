# AI attribution: This script was written with Claude Code (Anthropic), based on
# task instructions from the project author. Reviewed and run by the author.
# See ATTRIBUTION.md.
"""Alert state machine on top of per-window fall predictions.

The window classifier answers "does this 1-second window look like a fall?".
An alert should answer "has someone fallen and stayed down?". This state machine
turns the first into the second (diagram and rationale: docs/alert_logic.md):

    NORMAL --(window p_fall >= FALL_THRESHOLD)--> CANDIDATE
    CANDIDATE --(next window)--> WATCH            (CANDIDATE only marks the trigger)
    WATCH --(RECOVERY_WINDOWS consecutive ADL windows)--> NORMAL   (cancelled)
    WATCH --(WATCH_WINDOWS windows passed, >= VOTE_MIN_FALL of the
             last VOTE_WINDOWS predict fall)--> ALERT
    WATCH --(watch expired, vote fails)--> NORMAL  (expired)
    ALERT --(RECOVERY_WINDOWS consecutive ADL windows)--> NORMAL   (re-armed)

An alert is raised once per event: ALERT holds (no repeat alerts while the person
stays down) until the person is seen recovering.

Windows with no detected pose have no prediction ("unknown"). They cannot start
a candidate, they neither extend nor break a recovery streak, and they count as
"not fall" in the final vote (an alert needs positive evidence).

End of clip: recorded clips are often shorter than the watch. If a clip ends
during WATCH, the last state seen is assumed to continue (END_OF_CLIP_POLICY):
the last known prediction is repeated until the watch would have expired, and
the alert time is still CANDIDATE time + WATCH_WINDOWS * STRIDE_S. Each event
records whether it needed this extrapolation.
"""

from dataclasses import dataclass, field

# Timing of the window classifier (UR Fall: 30-frame windows, 15-frame stride, 30 fps)
WINDOW_S = 1.0            # each prediction covers 1 s of video
STRIDE_S = 0.5            # a new prediction every 0.5 s

# Thresholds
FALL_THRESHOLD = 0.5      # window p_fall at or above this = "fall window"
WATCH_WINDOWS = 20        # watch length: 20 windows x 0.5 s = 10 s after the candidate
VOTE_WINDOWS = 5          # final vote looks at the last 5 windows of the watch (2.5 s)
VOTE_MIN_FALL = 3         # majority of those 5 must still predict fall -> ALERT
RECOVERY_WINDOWS = 3      # 3 consecutive ADL windows (1.5 s) during the watch -> cancel
END_OF_CLIP_POLICY = "hold_last"  # clip ends mid-watch: repeat the last known prediction

# States
NORMAL, CANDIDATE, WATCH, ALERT = "NORMAL", "CANDIDATE", "WATCH", "ALERT"


@dataclass
class Event:
    """One pass through CANDIDATE -> WATCH and how it ended."""
    candidate_idx: int           # window index that triggered the candidate
    candidate_time_s: float
    outcome: str = ""            # "alert", "cancelled" or "expired"
    end_idx: int = -1            # window index where the outcome was decided (may lie past the clip end)
    end_time_s: float = 0.0
    extrapolated: bool = False   # True if the clip ended during the watch
    vote: list = field(default_factory=list)  # the final VOTE_WINDOWS labels (1 fall, 0 not)


def label(prob):
    """1 = fall window, 0 = ADL window, None = no prediction (no pose)."""
    if prob is None:
        return None
    return int(prob >= FALL_THRESHOLD)


def run(probs, times):
    """Run the state machine over one clip.

    probs: per-window p_fall in time order (None where the window has no pose).
    times: per-window decision time in seconds (end of the window).
    Returns (states, events): the state after each window, and every candidate event.
    """
    labels = [label(p) for p in probs]
    states, events = [], []
    state, ev, watch = NORMAL, None, []
    recovery = 0
    i = 0
    n = len(labels)
    last_known = 0
    while i < n or state in (CANDIDATE, WATCH):  # a watch started near the end still runs to a decision
        extrapolating = i >= n
        if extrapolating:  # clip ended mid-watch: hold the last known prediction
            lab, t = last_known, times[-1] + (i - n + 1) * STRIDE_S
        else:
            lab, t = labels[i], times[i]
            if lab is not None:
                last_known = lab

        if state == NORMAL:
            if lab == 1:
                state = CANDIDATE
                ev = Event(candidate_idx=i, candidate_time_s=t)
                events.append(ev)
                watch, recovery = [], 0
        elif state in (CANDIDATE, WATCH):
            state = WATCH
            watch.append(lab)
            ev.extrapolated |= extrapolating
            if lab == 0:
                recovery += 1
            elif lab == 1:
                recovery = 0
            if recovery >= RECOVERY_WINDOWS:
                ev.outcome, ev.end_idx, ev.end_time_s = "cancelled", i, t
                state = NORMAL
            elif len(watch) == WATCH_WINDOWS:
                ev.vote = [1 if x == 1 else 0 for x in watch[-VOTE_WINDOWS:]]
                ev.outcome, ev.end_idx, ev.end_time_s = ("alert" if sum(ev.vote) >= VOTE_MIN_FALL else "expired",
                                                         i, t)
                state = ALERT if ev.outcome == "alert" else NORMAL
                recovery = 0
        elif state == ALERT:  # hold until the person recovers, then re-arm
            recovery = recovery + 1 if lab == 0 else (0 if lab == 1 else recovery)
            if recovery >= RECOVERY_WINDOWS:
                state = NORMAL
        if not extrapolating:
            states.append(state)
        i += 1
    return states, events
