import cv2 as cv
import mediapipe as mp

mp_drawing = mp.solutions.drawing_utils
mp_holistic = mp.solutions.holistic

_HAND_SPEC = mp_drawing.DrawingSpec(color=(0, 0, 255), thickness=2, circle_radius=2)
_CONN_SPEC = mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2)


def create_holistic():
    return mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5)


def process(holistic, frame_bgr):
    image = cv.cvtColor(frame_bgr, cv.COLOR_BGR2RGB)
    image.flags.writeable = False
    results = holistic.process(image)
    image.flags.writeable = True
    return results


def log_landmarks(results):
    if results.left_hand_landmarks:
        print("Left Hand Landmarks:")
        for id, lm in enumerate(results.left_hand_landmarks.landmark):
            print(f"Landmark {id}: (x: {lm.x}, y: {lm.y}, z: {lm.z})")
    if results.right_hand_landmarks:
        print("Right Hand Landmarks:")
        for id, lm in enumerate(results.right_hand_landmarks.landmark):
            print(f"Landmark {id}: (x: {lm.x}, y: {lm.y}, z: {lm.z})")


def draw(frame_bgr, results):
    for hand_landmarks in (results.left_hand_landmarks, results.right_hand_landmarks):
        mp_drawing.draw_landmarks(frame_bgr, hand_landmarks, mp_holistic.HAND_CONNECTIONS, _HAND_SPEC, _CONN_SPEC)
    return frame_bgr
