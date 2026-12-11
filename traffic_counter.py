"""Analyze a prerecorded traffic video with YOLO and ByteTrack."""
import argparse
from collections import Counter
import csv
import math
from pathlib import Path
import sys
from tempfile import mkdtemp

from counter import LineCounter

VEHICLES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}


def normalized_line(value):
    try:
        coords = tuple(float(part) for part in value.split(","))
    except ValueError:
        coords = ()
    if len(coords) != 4 or not all(0 <= part <= 1 for part in coords):
        raise argparse.ArgumentTypeError("Use four coordinates from 0 to 1: x1,y1,x2,y2")
    if coords[:2] == coords[2:]:
        raise argparse.ArgumentTypeError("Line endpoints must be distinct")
    return coords


def draw_line(cv2, frame, start, end):
    cv2.line(frame, start, end, (0, 220, 255), 2)
    dx, dy = end[0] - start[0], end[1] - start[1]
    length = math.hypot(dx, dy)
    mx, my = (start[0] + end[0]) / 2, (start[1] + end[1]) / 2
    for sign, label in [(-1, "A"), (1, "B")]:
        origin = (round(mx - sign * 24 * dy / length), round(my + sign * 24 * dx / length))
        cv2.putText(frame, label, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 220, 255), 2)


def analyze(args, cv2, model):
    cap = cv2.VideoCapture(str(args.video))
    writer = None
    output = None
    succeeded = False
    totals = Counter()
    try:
        ok, frame = cap.read()
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not ok or not math.isfinite(fps) or fps <= 0:
            raise ValueError("Could not read video frames and frame rate")
        height, width = frame.shape[:2]
        x1, y1, x2, y2 = args.line
        start = (round(x1 * (width - 1)), round(y1 * (height - 1)))
        end = (round(x2 * (width - 1)), round(y2 * (height - 1)))
        counter = LineCounter(start, end)
        args.output.mkdir(parents=True, exist_ok=True)
        output = Path(mkdtemp(prefix="traffic-", dir=args.output))
        writer = cv2.VideoWriter(
            str(output / "annotated.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
            fps, (width, height),
        )
        if not writer.isOpened():
            raise ValueError("OpenCV could not open the MP4 video writer")
        frame_index = 0
        with (output / "crossings.csv").open("w", newline="", encoding="utf-8") as handle:
            csv_writer = csv.writer(handle)
            csv_writer.writerow(["frame", "time_seconds", "track_id", "vehicle", "direction"])
            while ok:
                result = model.track(
                    frame, persist=True, tracker="bytetrack.yaml", device=args.device,
                    classes=list(VEHICLES), verbose=False,
                )[0]
                boxes = result.boxes
                if boxes is not None and boxes.id is not None:
                    for track_id, class_id, bounds in zip(
                        boxes.id.int().tolist(), boxes.cls.int().tolist(), boxes.xyxy.tolist()
                    ):
                        left, top, right, bottom = bounds
                        direction = counter.update(track_id, ((left + right) / 2, bottom))
                        if direction:
                            vehicle = VEHICLES[class_id]
                            totals[direction] += 1
                            csv_writer.writerow(
                                [frame_index, f"{frame_index / fps:.3f}", track_id, vehicle, direction]
                            )
                overlay = result.plot()
                draw_line(cv2, overlay, start, end)
                label = f"A to B: {totals['A to B']}   B to A: {totals['B to A']}"
                cv2.putText(overlay, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 4)
                cv2.putText(overlay, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1)
                writer.write(overlay)
                frame_index += 1
                ok, frame = cap.read()
        succeeded = True
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if output is not None and not succeeded:
            for name in ("crossings.csv", "annotated.mp4"):
                (output / name).unlink(missing_ok=True)
            output.rmdir()
    return output, frame_index, totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path, help="Path to a local video")
    parser.add_argument("--line", type=normalized_line, default="0.1,0.5,0.9,0.5")
    parser.add_argument("--output", type=Path, default=Path("runs"))
    parser.add_argument("--device", default="cpu", help="Use 0 for the first CUDA GPU")
    parser.add_argument("--model", default="yolo26n.pt", help="YOLO model using COCO class IDs")
    args = parser.parse_args()
    if not args.video.is_file():
        parser.error(f"Video not found: {args.video}")
    try:
        import cv2
        from ultralytics import YOLO
    except ImportError as error:
        parser.exit(1, f"{error}. Install dependencies from requirements.txt.\n")
    try:
        output, frames, totals = analyze(args, cv2, YOLO(args.model))
    except (ValueError, OSError, RuntimeError, cv2.error) as error:
        parser.exit(1, f"Could not analyze video: {error}\n")
    print(f"Processed {frames} frames. A to B: {totals['A to B']}. B to A: {totals['B to A']}.")
    print(f"Results: {output.resolve()}")


if __name__ == "__main__":
    sys.exit(main())
