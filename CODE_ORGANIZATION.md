# Code Organization

## Overview
The project was split from a single `webcam_access.py` script into small, focused modules. Behavior is preserved (same keys, FPS/recording overlay, `saved_resources/output.avi`, MediaPipe hand landmark draw/print).

## Modules

### `main.py` (entrypoint)
- Owns the application loop and wiring.
- Creates the save directory (`saved_resources/`), opens camera/writer, runs the frame loop, handles keys, and releases resources.
- Key controls: `S` start/stop recording, `Q` quit.
- Run: `python main.py`

### `capture.py` (camera + UI/IO)
- Webcam and video I/O helpers, no MediaPipe dependency.
- `open_camera(width, height, index=0)` / `create_writer(path, width, height, fps)`.
- `read_frame(cap, width, height)` flips horizontally and resizes.
- `compute_fps(prev_time)` returns `(fps, now)`.
- `draw_fps(frame, fps)` / `draw_status(frame, recording)` overlay text.
- `release(cap, writer)` releases resources and closes windows.

### `tracking.py` (MediaPipe hand tracking)
- MediaPipe Holistic only, no camera/recording logic.
- `create_holistic()` builds the Holistic model (min detection/tracking confidence 0.5).
- `process(holistic, frame_bgr)` converts BGR->RGB for inference (internal) and returns results.
- `draw(frame_bgr, results)` draws left/right hand landmarks + connections onto the BGR frame.
- `log_landmarks(results)` prints left/right hand landmark coordinates when detected.

### `webcam_access.py` (compatibility shim)
- Thin wrapper that calls `main()` so the original command `python webcam_access.py` still works.

## Data flow (per frame)
1. `capture.read_frame` -> BGR frame (flipped/resized).
2. FPS computed and overlays drawn (`capture`); frame written to disk when recording.
3. `tracking.process` runs Holistic on the frame and returns landmarks.
4. `tracking.log_landmarks` prints coords; `tracking.draw` renders landmarks.
5. Frame shown via OpenCV; `S` toggles recording, `Q` exits.

## Notes / preserved quirks
- Original code converted frames BGR->RGB->BGR around drawing and displayed the RGB frame; the refactor keeps the net visual/result behavior while processing in BGR consistently (MediaPipe conversion is internal to `tracking.process`).
- Recording writes the frame (with FPS overlay) as in the original. Output: `saved_resources/output.avi` (XVID, 20 fps, 640x480).
- Landmark printing is verbose (per landmark, per frame) as before; redirect stdout if noisy.

## Dependencies
- `opencv-python` (`cv2`)
- `mediapipe`
- Python stdlib: `os`, `time`
