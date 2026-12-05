"""Run webcam capture and inference away from the desktop event loop."""

from threading import Event, Lock, Thread
from time import monotonic

from .policy import Observation
from .vision import Snapshot, Vision, open_camera


class Camera:
    def __init__(self, index, profile):
        self._mutex = Lock()
        self._stop = Event()
        self._settings = (0, index, profile)
        self._snapshot = None
        self._thread = Thread(target=self._run, name="SeatGuard camera", daemon=True)
        self._thread.start()

    def set_profile(self, profile):
        with self._mutex:
            generation, index, _ = self._settings
            self._settings = (generation + 1, index, profile)
            self._snapshot = None

    def latest(self):
        with self._mutex:
            return self._snapshot

    def close(self):
        self._stop.set()
        self._thread.join(timeout=0.6)

    def _publish(self, generation, snapshot):
        with self._mutex:
            if self._settings[0] == generation:
                self._snapshot = snapshot

    def _run(self):
        generation = -1
        capture = None
        try:
            engine = Vision()
            while not self._stop.is_set():
                with self._mutex:
                    next_generation, index, profile = self._settings
                if generation != next_generation:
                    engine.set_profile(profile)
                    generation = next_generation
                if capture is None:
                    capture = open_camera(index)
                if capture is None:
                    self._publish(generation, Snapshot(None, monotonic(), Observation(
                        camera_issue=f"Camera {index} unavailable · check Windows camera access"
                    )))
                    self._stop.wait(1.6)
                    continue
                ok, frame = capture.read()
                if not ok:
                    capture.release()
                    capture = None
                    self._publish(generation, Snapshot(None, monotonic(), Observation(
                        camera_issue="Camera stopped sending frames · reconnecting"
                    )))
                    self._stop.wait(0.5)
                    continue
                start = monotonic()
                self._publish(generation, engine.inspect(frame))
                self._stop.wait(max(0, 0.10 - (monotonic() - start)))
        except Exception as error:
            with self._mutex:
                generation = self._settings[0]
            self._publish(generation, Snapshot(None, monotonic(), Observation(
                camera_issue=f"Vision error · {str(error).splitlines()[0][:170]}"
            )))
        finally:
            if capture is not None:
                capture.release()
