import time
import cv2 as cv


def open_camera(width, height, index=0):
    cap = cv.VideoCapture(index)
    if not cap.isOpened():
        raise RuntimeError("Error: Could not open webcam")
    cap.set(cv.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv.CAP_PROP_FRAME_HEIGHT, height)
    return cap


def create_writer(path, width, height, fps=20.0):
    writer = cv.VideoWriter(path, cv.VideoWriter_fourcc(*"XVID"), fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError("Error: Could not initialize video writer")
    return writer


def read_frame(cap, width, height):
    ret, frame = cap.read()
    if not ret:
        return None
    frame = cv.flip(frame, 1)
    return cv.resize(frame, (width, height))


def compute_fps(prev_time):
    now = time.perf_counter()
    elapsed = now - prev_time
    return (1 / elapsed if elapsed > 0 else 0.0), now


def draw_fps(frame, fps):
    cv.putText(frame, f"FPS: {fps:.2f}", (10, 30), cv.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    return frame


def draw_status(frame, recording):
    if recording:
        cv.putText(frame, "RECORDING", (10, 65), cv.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    else:
        cv.putText(frame, "NOT RECORDING", (10, 65), cv.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    return frame


def release(cap, writer):
    cap.release()
    writer.release()
    cv.destroyAllWindows()
