# Human count in `/recognize` — design

## Intent

Hermes/Janus use Argus at the weighbridge gate. They now also need to know whether anyone is in the frame while a vehicle is weighed: a person standing on the platform skews the weight and is a safety risk. Argus will report how many people it sees.

## Goals

- Every `/recognize` response carries `human_count: int`, `0` when nobody is seen.
- Counted from the whole frame, independent of which tier read the plate and of `ENABLE_MULTI_VEHICLE_OCR`.
- No extra model and no extra inference pass.

## Non-goals

Person boxes, per-vehicle occupant counts, limiting the count to a platform zone, tracking across frames, any change to the plate tiers.

## Anti-goals

- Slowing down plate reads on the Pi.
- Breaking existing clients: no existing field changes.

## Approaches

1. **Count from the existing YOLO pass (chosen).** YOLO26n already detects COCO class 0 `person`; the parser discards it today. Zero added latency.
2. Separate person-detection model or second pass: more latency on the Pi, detects nothing more.

Only approach 1 fits.

## Decided (by the user)

- Purpose: safety; count **every person in the frame**, inside or outside a vehicle.
- Response: count only, as one top-level field `human_count`.

## Builder's calls (stated in the conversation, not objected to)

- Field name `human_count`, type `int`, default `0`, always present.
- Threshold: new constant `HUMAN_CONF_THRESH` in `app/core/constants.py`, started at 0.35 (same as vehicles). After checking real frames it is **0.30**: at 0.35 a clearly visible driver (`tests/images/19.jpg`, 0.32) was missed; 0.25 would add a likely false positive on cab decorations (`tests/images/47.jpg`, 0.27). The model is called with `conf = min(vehicle, human)` thresholds so the value is not capped by Ultralytics' 0.25 default.
- No minimum box-area filter for people (unlike vehicles), so small or partly hidden people count.
- A driver visible through the windscreen counts. "Nobody on the scale" is `human_count == 0` only if drivers step out; the spec says so for clients.
- People visible beyond the platform count too; camera framing decides what "near the scale" means.
- The existing `MAX_DETECTIONS = 100` cap applies to people as it does to all detections.

## Left to the builder

Exact plumbing between detector, orchestrator and response; test layout.
