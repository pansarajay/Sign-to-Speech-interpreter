import os
import time
import cv2 as cv

from capture import open_camera, create_writer, read_frame, compute_fps, draw_fps, draw_status, release
from tracking import create_holistic, process, draw, log_landmarks

WIDTH = 640
HEIGHT = 480
OUTPUT = "saved_resources/output.avi"


def main():
    os.makedirs("saved_resources", exist_ok=True)
    cap = open_camera(WIDTH, HEIGHT)
    writer = create_writer(OUTPUT, WIDTH, HEIGHT)
    prev_time = time.perf_counter()
    recording = False

    print("================================")
    print("       WEBCAM APPLICATION")
    print("================================")
    print("Press S : Start / Stop Recording")
    print("Press Q : Quit Application")
    print("================================")

    try:
        with create_holistic() as holistic:
            while True:
                frame = read_frame(cap, WIDTH, HEIGHT)
                if frame is None:
                    print("Error: Could not read frame")
                    break

                fps, prev_time = compute_fps(prev_time)
                frame = draw_fps(frame, fps)
                if recording:
                    writer.write(frame)
                frame = draw_status(frame, recording)

                results = process(holistic, frame)
                log_landmarks(results)
                frame = draw(frame, results)

                cv.imshow("OpenCV Webcam", frame)
                key = cv.waitKey(1) & 0xFF
                if key == ord("s"):
                    recording = not recording
                    print("Recording started..." if recording else "Recording stopped.")
                elif key == ord("q"):
                    print("Closing webcam application...")
                    break
    finally:
        release(cap, writer)
        print("Webcam resources released.")
        print("Application closed successfully.")


if __name__ == "__main__":
    main()
