# Provisional practice rules

These rules describe the included offline runner only. Follow the organizers' published rules for official eligibility, permitted approaches, submission limits, adjudication and scoring. This pack does not set any of those terms.

## Practice lap

- Each run is one driver on a circular track. It starts on the centerline, pointed in the lap direction, from rest. Speed ramps to the configured target automatically.
- At each control step the policy gets one forward RGB camera frame and the current speed in meters per second. It returns one finite steering scalar in `[-1, 1]`, where positive means left. The practice runner does not provide throttle or brake control.
- A lap is valid only after one full net forward revolution while remaining on the track at every simulation step and before exhausting the step limit. The runner rejects invalid steering instead of silently clipping it; the starter model clips its own predictions before returning them.
- The reported lap time uses simulated time, not cloud wall time. There is no leaderboard, opponent traffic, official time trial or shared race in this runner.

The provisional values are in [`participants/config.py`](participants/config.py): 96×64 RGB, 90° horizontal field of view, 7.0 m/s target speed and 400 steps at 0.1 s per step. These are offline stand-ins because the actual prototype values are unavailable to this pack.
