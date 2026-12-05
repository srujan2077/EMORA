# Known limitations

- The locked test split was not loaded, inspected, predicted, or evaluated.
- The validation model score is descriptive; it is not a new test estimate.
- Sad and Anger are independent multi-label outputs. They co-occur in 65 of 973
  validation windows (6.68%), and Sad-only and Anger-only windows are both
  common. A single dominant label is not ground truth for multi-label data.
- The exact video described as “Sad-for-Anger” was not identifiable from the
  available local records. The diagnostic therefore uses validation predictions
  and preserves target-segment/video identifiers.
- A complete raw-media upload was not run because no permitted local sample
  video/audio pair was available. API validation, startup, health, and focused
  inference tests were run.
- The API emits FastAPI lifecycle and dependency deprecation/model-loading
  warnings; these did not prevent startup.
- Mark 1 dataset readiness is false because the local COVAREP files are absent.
  Mark 3 remains independently loaded and ready.
- No new checkpoint was trained or deployed.
