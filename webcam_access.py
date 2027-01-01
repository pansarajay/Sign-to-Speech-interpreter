from matplotlib import image

import mediapipe as mp
import cv2 as cv
import time
import os

# Initialize MediaPipe
mp_drawing = mp.solutions.drawing_utils
mp_holistic = mp.solutions.holistic


#Drawing specifications
drawing_spec = mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2)

# 1. CREATE SAVE DIRECTORY

os.makedirs("saved_resources", exist_ok=True)

# 2. OPEN WEBCAM

video_capture = cv.VideoCapture(0)

if not video_capture.isOpened():
    print("Error: Could not open webcam")
    exit()

# 3. SET FRAME DIMENSIONS

frame_width = 640
frame_height = 480

video_capture.set(cv.CAP_PROP_FRAME_WIDTH, frame_width)
video_capture.set(cv.CAP_PROP_FRAME_HEIGHT, frame_height)


# 4. INITIALIZE VIDEO WRITER

codec = cv.VideoWriter_fourcc(*'XVID')

video_writer = cv.VideoWriter(
    'saved_resources/output.avi',
    codec,
    20.0,
    (frame_width, frame_height)
)

if not video_writer.isOpened():
    print("Error: Could not initialize video writer")
    video_capture.release()
    exit()


# 5. FPS VARIABLES


prev_time = time.perf_counter()

# Recording status
recording = False

print("================================")
print("       WEBCAM APPLICATION")
print("================================")
print("Press S : Start / Stop Recording")
print("Press Q : Quit Application")
print("================================")


# 6. MAIN WEBCAM LOOP

try:
    with mp_holistic.Holistic(
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
) as holistic:

        while True:

            # Capture frame
            ret, frame = video_capture.read()

            if not ret:
                print("Error: Could not read frame")
                break

            # Flip frame horizontally
            frame = cv.flip(frame, 1)

            # Resize frame
            frame = cv.resize(
                frame,
                (frame_width, frame_height)
            )


            # 7. CALCULATE FPS

            current_time = time.perf_counter()

            elapsed_time = current_time - prev_time

            fps = 1 / elapsed_time if elapsed_time > 0 else 0

            prev_time = current_time


            # 8. DISPLAY FPS

            cv.putText(
                frame,
                f"FPS: {fps:.2f}",
                (10, 30),
                cv.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )


            # 9. RECORDING STATUS

            if recording:

                video_writer.write(frame)

                cv.putText(
                    frame,
                    "RECORDING",
                    (10, 65),
                    cv.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 0, 255),
                    2
                )

            else:

                cv.putText(
                    frame,
                    "NOT RECORDING",
                    (10, 65),
                    cv.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    2
                )

            # Improve performance
            frame.flags.writeable = False

            # Process image
            results = holistic.process(frame)

            #print coordinates of left and right hand landmarks
            if results.left_hand_landmarks:
                print("Left Hand Landmarks:")
                for id, lm in enumerate(results.left_hand_landmarks.landmark):
                    print(f"Landmark {id}: (x: {lm.x}, y: {lm.y}, z: {lm.z})")

            if results.right_hand_landmarks:
                print("Right Hand Landmarks:")
                for id, lm in enumerate(results.right_hand_landmarks.landmark):
                    print(f"Landmark {id}: (x: {lm.x}, y: {lm.y}, z: {lm.z})")

            # Make image writeable again
            frame.flags.writeable = True

            # Convert RGB back to BGR
            frame = cv.cvtColor(frame, cv.COLOR_RGB2BGR)

            # Draw left hand landmarks
            mp_drawing.draw_landmarks(
            frame,
            results.left_hand_landmarks,
            mp_holistic.HAND_CONNECTIONS,
            mp_drawing.DrawingSpec(color=(0, 0, 255), thickness=2, circle_radius=2),
            mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2)
            )

            # Draw right hand landmarks
            mp_drawing.draw_landmarks(
            frame,
            results.right_hand_landmarks,
            mp_holistic.HAND_CONNECTIONS,
            mp_drawing.DrawingSpec(color=(0, 0, 255), thickness=2, circle_radius=2),
            mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2)
            )
            # Convert BGR back to RGB for display
            frame = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
            
            # 10. DISPLAY VIDEO

            cv.imshow("OpenCV Webcam", frame)

            # Keyboard input
            key = cv.waitKey(1) & 0xFF

            # Start / Stop recording
            if key == ord('s'):

                recording = not recording

                if recording:
                    print("Recording started...")
                else:
                    print("Recording stopped.")

            # Exit application
            elif key == ord('q'):
                print("Closing webcam application...")
                break

finally:


    # 11. RELEASE RESOURCES


    video_capture.release()
    video_writer.release()

    cv.destroyAllWindows()

    print("Webcam resources released.")
    print("Application closed successfully.")
