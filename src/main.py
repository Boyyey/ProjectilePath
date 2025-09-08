import cv2

from src.utils.config import load_config
from src.utils.timing import FpsCounter
from src.vision.detector import ColorBlobDetector
from src.vision.tracker import HybridTracker
from src.physics.predictor import PhysicsPredictor
from src.viz.overlay import draw_detection, draw_text, draw_trail, draw_prediction
from src.vision.calibration import Calibrator
from src.viz.panel import draw_status_panel


def main() -> None:
    cfg = load_config()
    cap = cv2.VideoCapture(cfg.camera.camera_index)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg.camera.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.camera.height)
    cap.set(cv2.CAP_PROP_FPS, cfg.camera.fps)

    if not cap.isOpened():
        print("Error: Cannot open webcam")
        return

    detector = ColorBlobDetector(cfg.detection)
    tracker = HybridTracker(cfg.tracking)
    predictor = PhysicsPredictor(cfg.physics)
    calibrator = Calibrator(cfg.calibration)
    fps_counter = FpsCounter()
    trail_points: list[tuple[int, int]] = []
    time_origin = None

    show_mask = False
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        detection = detector.detect(frame)
        if detection is not None and tracker.tracker is None:
            tracker.init(frame, detection.bbox)

        state = tracker.update(frame) if tracker.tracker is not None else None
        if state is not None and state.ok:
            draw_detection(frame, state.bbox, state.center, cfg.viz)
            trail_points.append(state.center)
            if len(trail_points) > cfg.viz.draw_trail_length:
                trail_points = trail_points[-cfg.viz.draw_trail_length :]

            # Physics prediction pipeline (use pixel space for now; calibration later)
            if time_origin is None:
                time_origin = cv2.getTickCount() / cv2.getTickFrequency()
            now_s = cv2.getTickCount() / cv2.getTickFrequency()
            t = now_s - time_origin
            x_px, y_px = state.center
            # In pixel space, treat +down as positive; for physics, we'll invert y for display stability
            predictor.add_sample(t, float(x_px), float(-y_px))

            pred = predictor.predict(horizon_s=1.5, num_points=cfg.viz.draw_predicted_points)
            if pred is not None:
                # Convert predicted world (pixel) coords back to image coords (invert y)
                pred_pixels = [(int(x), int(-y)) for (x, y) in pred.points]
                draw_prediction(frame, pred_pixels, cfg.viz)
        if trail_points:
            draw_trail(frame, trail_points)

        fps = fps_counter.tick()

        # Draw predicted landing point if trajectory intersects bottom border
        # Simple heuristic: take last predicted points and pick the one with max y
        landing_text = "-"
        if predictor.samples:
            pred = predictor.predict(horizon_s=2.0, num_points=cfg.viz.draw_predicted_points)
            if pred is not None and len(pred.points) > 0:
                pred_pixels = [(int(x), int(-y)) for (x, y) in pred.points]
                draw_prediction(frame, pred_pixels, cfg.viz)
                # Estimate landing x where y crosses bottom of frame
                h = frame.shape[0]
                for i in range(1, len(pred_pixels)):
                    y_prev = pred_pixels[i - 1][1]
                    y_curr = pred_pixels[i][1]
                    if y_prev < h and y_curr >= h:
                        landing_text = f"x≈{pred_pixels[i][0]}px"
                        break

        # Calibration annotation
        calibrator.annotate(frame)

        # Status panel
        stats = {
            "FPS": f"{fps:5.1f}",
            "Trail": str(len(trail_points)),
            "Landing": landing_text,
        }
        draw_status_panel(frame, stats)

        cv2.imshow("ProjectilePath", frame)
        if show_mask:
            try:
                mask = detector.debug_mask(frame)
                cv2.imshow("Mask", mask)
            except Exception:
                pass
        key = cv2.waitKey(1) & 0xFF
        # Interactive controls
        if key == ord("c"):
            calibrator.start(known_distance_m=0.3)  # default 30 cm; user can adjust later
        elif key == 27:  # ESC cancels calibration
            calibrator.state.active = False
        elif key == ord("q"):
            break
        elif key == ord("r"):
            trail_points.clear()
            predictor.samples.clear()
            time_origin = None
            tracker.tracker = None
            tracker.prev_gray = None
            tracker.points_prev = None
        elif key == ord("m"):
            show_mask = not show_mask
        elif key == ord("s"):
            # Manual ROI selection to init tracker if detection fails
            bbox = cv2.selectROI("ProjectilePath", frame, False, False)
            if bbox is not None and bbox[2] > 0 and bbox[3] > 0:
                tracker.init(frame, tuple(map(int, bbox)))

        # Handle calibration clicks
        if calibrator.state.active and detection is not None:
            # pick center of detection as click proxy for convenience
            calibrator.handle_click(*detection.center)

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()


