## Byte Tracker

Implementation of ByteTracker algorithm taken from https://github.com/Vertical-Beach/ByteTrack-cpp

Tracks detected 2d-bounding boxes across frames and assigns global object labelss

### Changes from the original port

- `STrack::predict()` now refreshes the track's box from the predicted Kalman
  state (`updateRect()`). The port only advanced the Kalman mean, so
  association (`calcIouDistance`, which uses `getRect()`) used each track's
  last updated box instead of its predicted one, i.e. no motion prediction.
  The original (Python) ByteTrack computes the box from the predicted mean.
