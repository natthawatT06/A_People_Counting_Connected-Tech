from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
from ultralytics import YOLO


PERSON_CLASS_ID = 0


@dataclass(frozen=True)
class Point:
    x: int
    y: int


@dataclass(frozen=True)
class CountingLine:
    start: Point
    end: Point

    def side(self, point: Point) -> float:
        """Signed side of a point relative to the directed line."""
        return (
            (self.end.x - self.start.x) * (point.y - self.start.y)
            - (self.end.y - self.start.y) * (point.x - self.start.x)
        )


@dataclass
class CountEvent:
    track_id: int
    frame_index: int
    direction: str
    reid_duplicate_of: int | None = None


@dataclass(frozen=True)
class RegionOfInterest:
    top_left: Point
    bottom_right: Point

    def contains(self, point: Point) -> bool:
        return (
            self.top_left.x <= point.x <= self.bottom_right.x
            and self.top_left.y <= point.y <= self.bottom_right.y
        )


@dataclass
class CountedAppearance:
    track_id: int
    frame_index: int
    signature: np.ndarray


def parse_line(value: str | None, width: int, height: int) -> CountingLine:
    if value is None:
        return CountingLine(Point(0, height // 2), Point(width - 1, height // 2))

    parts = [int(part.strip()) for part in value.split(",")]
    if len(parts) != 4:
        raise ValueError("--line must use x1,y1,x2,y2 format")

    x1, y1, x2, y2 = parts
    return CountingLine(Point(x1, y1), Point(x2, y2))


def parse_roi(value: str | None) -> RegionOfInterest | None:
    if value is None:
        return None

    parts = [int(part.strip()) for part in value.split(",")]
    if len(parts) != 4:
        raise ValueError("--roi must use x1,y1,x2,y2 format")

    x1, y1, x2, y2 = parts
    return RegionOfInterest(
        Point(min(x1, x2), min(y1, y2)),
        Point(max(x1, x2), max(y1, y2)),
    )


def center_from_xyxy(box: Iterable[float]) -> Point:
    x1, y1, x2, y2 = box
    return Point(int((x1 + x2) / 2), int((y1 + y2) / 2))


def anchor_from_xyxy(box: Iterable[float], anchor: str) -> Point:
    x1, y1, x2, y2 = box
    center_x = int((x1 + x2) / 2)
    if anchor == "bottom":
        return Point(center_x, int(y2))
    return Point(center_x, int((y1 + y2) / 2))


def crossing_direction(previous_side: float, current_side: float) -> str | None:
    if previous_side == 0 or current_side == 0:
        return None
    if previous_side < 0 < current_side:
        return "positive"
    if previous_side > 0 > current_side:
        return "negative"
    return None


def normalized_hsv_histogram(crop: np.ndarray) -> np.ndarray | None:
    if crop.size == 0:
        return None

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, [12, 8, 8], [0, 180, 0, 256, 0, 256])
    hist = cv2.normalize(hist, hist).flatten()
    return hist.astype(np.float32)


def extract_appearance_signature(frame: np.ndarray, box: Iterable[float]) -> np.ndarray | None:
    x1, y1, x2, y2 = [int(v) for v in box]
    height, width = frame.shape[:2]
    x1 = max(0, min(width - 1, x1))
    x2 = max(0, min(width, x2))
    y1 = max(0, min(height - 1, y1))
    y2 = max(0, min(height, y2))

    if x2 <= x1 or y2 <= y1:
        return None

    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return None

    crop_h, crop_w = crop.shape[:2]
    upper_body = crop[int(crop_h * 0.15) : int(crop_h * 0.58), int(crop_w * 0.10) : int(crop_w * 0.90)]
    if upper_body.size == 0:
        upper_body = crop

    upper_hist = normalized_hsv_histogram(upper_body)
    if upper_hist is None:
        return None

    # Use pants/lower-body color only when the person box is tall enough.
    # This avoids treating a torso-only or heavily occluded crop as pants.
    aspect_ratio = crop_h / max(1, crop_w)
    has_reliable_lower_body = crop_h >= 120 and aspect_ratio >= 1.35
    if not has_reliable_lower_body:
        lower_hist = np.zeros_like(upper_hist)
        lower_weight = 0.0
    else:
        lower_body = crop[int(crop_h * 0.55) : int(crop_h * 0.95), int(crop_w * 0.12) : int(crop_w * 0.88)]
        lower_hist = normalized_hsv_histogram(lower_body)
        if lower_hist is None:
            lower_hist = np.zeros_like(upper_hist)
            lower_weight = 0.0
        else:
            lower_weight = 0.35

    signature = np.concatenate([upper_hist * 0.65, lower_hist * lower_weight])
    norm = np.linalg.norm(signature)
    if norm > 0:
        signature = signature / norm
    return signature.astype(np.float32)


def appearance_similarity(first: np.ndarray, second: np.ndarray) -> float:
    return float(cv2.compareHist(first, second, cv2.HISTCMP_CORREL))


def find_reid_duplicate(
    signature: np.ndarray | None,
    counted_appearances: list[CountedAppearance],
    frame_index: int,
    frame_ttl: int,
    threshold: float,
) -> CountedAppearance | None:
    if signature is None:
        return None

    best_match: CountedAppearance | None = None
    best_score = threshold
    for appearance in counted_appearances:
        if frame_index - appearance.frame_index > frame_ttl:
            continue

        score = appearance_similarity(signature, appearance.signature)
        if score >= best_score:
            best_score = score
            best_match = appearance

    return best_match


def draw_label(frame: np.ndarray, text: str, origin: tuple[int, int]) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.7
    thickness = 2
    padding = 8
    (text_width, text_height), baseline = cv2.getTextSize(text, font, scale, thickness)
    x, y = origin

    cv2.rectangle(
        frame,
        (x - padding, y - text_height - padding),
        (x + text_width + padding, y + baseline + padding),
        (20, 20, 20),
        -1,
    )
    cv2.putText(frame, text, (x, y), font, scale, (255, 255, 255), thickness, cv2.LINE_AA)


def fourcc_for_output(path: Path) -> int:
    if path.suffix.lower() in {".avi"}:
        return cv2.VideoWriter_fourcc(*"XVID")
    return cv2.VideoWriter_fourcc(*"mp4v")


def process_video(
    source: Path,
    output: Path,
    model_name: str,
    line_value: str | None,
    roi_value: str | None,
    confidence: float,
    iou: float,
    direction_filter: str,
    tracker_config: str,
    anchor: str,
    use_reid: bool,
    reid_ttl_frames: int,
    reid_threshold: float,
    show_preview: bool,
) -> dict:
    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {source}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    counting_line = parse_line(line_value, width, height)
    roi = parse_roi(roi_value)
    output.parent.mkdir(parents=True, exist_ok=True)

    writer = cv2.VideoWriter(str(output), fourcc_for_output(output), fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Could not create output video: {output}")

    model = YOLO(model_name)
    last_centers: dict[int, Point] = {}
    counted_ids: set[int] = set()
    counted_appearances: list[CountedAppearance] = []
    events: list[CountEvent] = []
    suppressed_reid_duplicates = 0

    stream = model.track(
        source=str(source),
        stream=True,
        persist=True,
        tracker=tracker_config,
        classes=[PERSON_CLASS_ID],
        conf=confidence,
        iou=iou,
        verbose=False,
    )

    for frame_index, result in enumerate(stream):
        frame = result.orig_img.copy()
        boxes = result.boxes

        cv2.line(
            frame,
            (counting_line.start.x, counting_line.start.y),
            (counting_line.end.x, counting_line.end.y),
            (0, 215, 255),
            3,
        )
        if roi is not None:
            cv2.rectangle(
                frame,
                (roi.top_left.x, roi.top_left.y),
                (roi.bottom_right.x, roi.bottom_right.y),
                (255, 140, 0),
                3,
            )

        if boxes is not None and boxes.id is not None:
            xyxy = boxes.xyxy.cpu().numpy()
            track_ids = boxes.id.cpu().numpy().astype(int)
            confidences = boxes.conf.cpu().numpy()

            for box, track_id, score in zip(xyxy, track_ids, confidences):
                center = anchor_from_xyxy(box, anchor)
                if roi is not None and not roi.contains(center):
                    continue

                previous_center = last_centers.get(track_id)

                if previous_center is not None and track_id not in counted_ids:
                    previous_side = counting_line.side(previous_center)
                    current_side = counting_line.side(center)
                    direction = crossing_direction(previous_side, current_side)

                    if direction is not None and direction_filter in {"both", direction}:
                        signature = extract_appearance_signature(frame, box)
                        duplicate = None
                        if use_reid:
                            duplicate = find_reid_duplicate(
                                signature,
                                counted_appearances,
                                frame_index,
                                reid_ttl_frames,
                                reid_threshold,
                            )

                        counted_ids.add(track_id)
                        if duplicate is None:
                            events.append(CountEvent(int(track_id), int(frame_index), direction))
                            if signature is not None:
                                counted_appearances.append(
                                    CountedAppearance(int(track_id), int(frame_index), signature)
                                )
                        else:
                            suppressed_reid_duplicates += 1

                last_centers[track_id] = center

                x1, y1, x2, y2 = [int(v) for v in box]
                cv2.rectangle(frame, (x1, y1), (x2, y2), (30, 210, 120), 2)
                cv2.circle(frame, (center.x, center.y), 4, (0, 255, 255), -1)
                cv2.putText(
                    frame,
                    f"ID {track_id} {score:.2f}",
                    (x1, max(20, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (30, 210, 120),
                    2,
                    cv2.LINE_AA,
                )

        draw_label(frame, f"People count: {len(events)}", (18, 42))
        if use_reid:
            draw_label(frame, f"ReID filtered: {suppressed_reid_duplicates}", (18, 84))
        if total_frames > 0:
            draw_label(frame, f"Frame: {frame_index + 1}/{total_frames}", (18, 126 if use_reid else 84))

        writer.write(frame)

        if show_preview:
            cv2.imshow("People Counting", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    writer.release()
    if show_preview:
        cv2.destroyAllWindows()

    summary = {
        "source": str(source),
        "output_video": str(output),
        "model": model_name,
        "counting_line": {
            "start": {"x": counting_line.start.x, "y": counting_line.start.y},
            "end": {"x": counting_line.end.x, "y": counting_line.end.y},
        },
        "roi": None
        if roi is None
        else {
            "top_left": {"x": roi.top_left.x, "y": roi.top_left.y},
            "bottom_right": {"x": roi.bottom_right.x, "y": roi.bottom_right.y},
        },
        "direction_filter": direction_filter,
        "anchor": anchor,
        "reid": {
            "enabled": use_reid,
            "ttl_frames": reid_ttl_frames,
            "similarity_threshold": reid_threshold,
            "suppressed_duplicates": suppressed_reid_duplicates,
            "method": "HSV upper-body + guarded lower-body color histogram",
        },
        "number_of_people": len(events),
        "events": [event.__dict__ for event in events],
    }

    summary_path = output.with_suffix(".json")
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Count people crossing a line in a video.")
    parser.add_argument("--source", required=True, type=Path, help="Input video path")
    parser.add_argument("--output", default=Path("outputs/result.mp4"), type=Path, help="Output video path")
    parser.add_argument("--model", default="yolo11n.pt", help="YOLO model weights")
    parser.add_argument("--line", default=None, help="Counting line as x1,y1,x2,y2. Default: horizontal center line")
    parser.add_argument("--roi", default=None, help="Region of interest as x1,y1,x2,y2. Only centers inside ROI are counted")
    parser.add_argument("--conf", default=0.35, type=float, help="Detection confidence threshold")
    parser.add_argument("--iou", default=0.5, type=float, help="NMS IoU threshold")
    parser.add_argument(
        "--direction",
        choices=["both", "positive", "negative"],
        default="both",
        help="Which crossing direction to count",
    )
    parser.add_argument("--tracker", default="bytetrack.yaml", help="Ultralytics tracker config")
    parser.add_argument(
        "--anchor",
        choices=["center", "bottom"],
        default="center",
        help="Point used for line crossing: bounding-box center or bottom-center foot point",
    )
    parser.add_argument("--reid", action="store_true", help="Enable lightweight appearance Re-ID duplicate filtering")
    parser.add_argument("--reid-ttl", default=150, type=int, help="Frames to remember counted appearances for Re-ID")
    parser.add_argument("--reid-threshold", default=0.82, type=float, help="Appearance similarity threshold for Re-ID duplicate filtering")
    parser.add_argument("--show", action="store_true", help="Show live preview while processing")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    summary = process_video(
        source=args.source,
        output=args.output,
        model_name=args.model,
        line_value=args.line,
        roi_value=args.roi,
        confidence=args.conf,
        iou=args.iou,
        direction_filter=args.direction,
        tracker_config=args.tracker,
        anchor=args.anchor,
        use_reid=args.reid,
        reid_ttl_frames=args.reid_ttl,
        reid_threshold=args.reid_threshold,
        show_preview=args.show,
    )
    print(f"Number of people: {summary['number_of_people']}")
    print(f"Result video: {summary['output_video']}")
    print(f"Summary JSON: {Path(summary['output_video']).with_suffix('.json')}")


if __name__ == "__main__":
    main()
