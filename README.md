# People Counting - Break Area Flow Analytics

## Objective

Count people walking through a video using computer vision.

This solution uses:

- `YOLO11n` for person detection
- `ByteTrack` for multi-object tracking
- a single virtual `Counting Line` for people counting
- optional lightweight `Re-ID audit` for checking possible duplicate counts

## Final Result

```text
Number of people: 76
Main result video: result_yolo11n.mp4
```

VDO Result:

```text
<PASTE_GOOGLE_DRIVE_OR_YOUTUBE_LINK_HERE>
```

## Short Idea

YOLO detects people in each frame, then ByteTrack assigns a stable `track_id` to each person across frames. The system calculates the center point of each bounding box and counts a person once when that point crosses the virtual counting line. This avoids counting the same person repeatedly in every frame.

For the break-area use case, the output can also be used as people-flow analytics: it tells how many people walked through the room exit area during break time, and the event log can be used to analyze peak flow or crowding risk.

## Files

```text
people_counter.py        Main source code
requirements.txt         Python dependencies
README.md                How to run and project explanation
streamlit_app.py         Optional dashboard demo
result_yolo11n.json      Count result summary
```

The result video is not included in GitHub because it is large. Please use the Google Drive or YouTube link above.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Run People Counting

```bash
python people_counter.py --source entrance.mov --output result_yolo11n.mp4 --model yolo11n.pt
```

The script outputs:

```text
result_yolo11n.mp4
result_yolo11n.json
```

## Run With Re-ID Audit

```bash
python people_counter.py --source entrance.mov --output result_yolo11n_reid.mp4 --model yolo11n.pt --reid
```

Re-ID is used as an audit signal, not as the final automatic count. It helps flag possible duplicate counts when the tracker loses a person and gives them a new ID.

## Run Streamlit Dashboard

```bash
streamlit run streamlit_app.py
```

The dashboard shows:

- final count
- Re-ID audit count
- output video preview
- event timeline
- operational insight for break-area monitoring

## Method Summary

```text
Input video
-> YOLO11n detects person bounding boxes
-> ByteTrack assigns track IDs
-> calculate bounding-box center point
-> count once when center crosses the counting line
-> write annotated video and JSON summary
```

## Result Interpretation

```text
Final reported count: 76
Re-ID audit count: 75
Potential duplicate event: 1
```

I report `76` as the final answer because it is the most explainable baseline result using one counting line. The Re-ID result is included to show uncertainty and possible duplicate review points.

## Limitations

- Heavy occlusion can cause tracker ID switches.
- If a person leaves and re-enters with a new ID, they may be counted again.
- The counting line position affects the result.
- Lightweight Re-ID using color histograms is less robust than deep Re-ID models.
