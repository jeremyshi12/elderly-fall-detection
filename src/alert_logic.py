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


class AlertStateMachine:
    """Incremental state machine: call step() once per window, finish() when the input ends.

    The thresholds default to the module constants; the app passes others for its
    sensitivity modes (e.g. a lower fall threshold and a shorter watch).
    """

    def __init__(self, fall_threshold=FALL_THRESHOLD, watch_windows=WATCH_WINDOWS, vote_windows=VOTE_WINDOWS,
                 vote_min_fall=VOTE_MIN_FALL, recovery_windows=RECOVERY_WINDOWS, stride_s=STRIDE_S):
        self.fall_threshold = fall_threshold
        self.watch_windows = watch_windows
        self.vote_windows = vote_windows
        self.vote_min_fall = vote_min_fall
        self.recovery_windows = recovery_windows
        self.stride_s = stride_s
        self.state = NORMAL
        self.events = []
        self._ev, self._watch, self._recovery = None, [], 0
        self._i, self._last_known, self._last_t = 0, 0, 0.0

    def label(self, prob):
        """1 = fall window, 0 = ADL window, None = no prediction (no pose)."""
        return None if prob is None else int(prob >= self.fall_threshold)

    @property
    def watch_remaining_s(self):
        """Seconds left in the current watch (0 outside CANDIDATE/WATCH)."""
        if self.state not in (CANDIDATE, WATCH):
            return 0.0
        return (self.watch_windows - len(self._watch)) * self.stride_s

    def step(self, prob, t):
        """Feed one window's p_fall (None = no pose) decided at time t. Returns the event it resolved, if any."""
        lab = self.label(prob)
        if lab is not None:
            self._last_known = lab
        self._last_t = t
        return self._advance(lab, t, extrapolating=False)

    def finish(self):
        """Input ended: if a watch is open, hold the last known prediction (END_OF_CLIP_POLICY) until it resolves.

        Returns the events resolved this way."""
        resolved, k = [], 0
        while self.state in (CANDIDATE, WATCH):
            k += 1
            ev = self._advance(self._last_known, self._last_t + k * self.stride_s, extrapolating=True)
            if ev:
                resolved.append(ev)
        return resolved

    def _advance(self, lab, t, extrapolating):
        i, resolved = self._i, None
        if self.state == NORMAL:
            if lab == 1:
                self.state = CANDIDATE
                self._ev = Event(candidate_idx=i, candidate_time_s=t)
                self.events.append(self._ev)
                self._watch, self._recovery = [], 0
        elif self.state in (CANDIDATE, WATCH):
            ev = self._ev
            self.state = WATCH
            self._watch.append(lab)
            ev.extrapolated |= extrapolating
            if lab == 0:
                self._recovery += 1
            elif lab == 1:
                self._recovery = 0
            if self._recovery >= self.recovery_windows:
                ev.outcome, ev.end_idx, ev.end_time_s = "cancelled", i, t
                self.state, resolved = NORMAL, ev
            elif len(self._watch) == self.watch_windows:
                ev.vote = [1 if x == 1 else 0 for x in self._watch[-self.vote_windows:]]
                ev.outcome = "alert" if sum(ev.vote) >= self.vote_min_fall else "expired"
                ev.end_idx, ev.end_time_s = i, t
                self.state = ALERT if ev.outcome == "alert" else NORMAL
                self._recovery, resolved = 0, ev
        elif self.state == ALERT:  # hold until the person recovers, then re-arm
            self._recovery = self._recovery + 1 if lab == 0 else (0 if lab == 1 else self._recovery)
            if self._recovery >= self.recovery_windows:
                self.state = NORMAL
        self._i += 1
        return resolved


def label(prob):
    """1 = fall window, 0 = ADL window, None = no prediction (no pose)."""
    if prob is None:
        return None
    return int(prob >= FALL_THRESHOLD)


def run(probs, times):
    """Run the state machine over one recorded clip (used by src/evaluate_events.py).

    probs: per-window p_fall in time order (None where the window has no pose).
    times: per-window decision time in seconds (end of the window).
    Returns (states, events): the state after each window, and every candidate event.
    """
    sm = AlertStateMachine()
    states = []
    for p, t in zip(probs, times):
        sm.step(p, t)
        states.append(sm.state)
    sm.finish()
    return states, sm.events
