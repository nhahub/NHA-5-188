"""Keep only the newest CCTV frame when inference falls behind."""

from threading import Condition, Thread


class LatestFrameCapture:
    def __init__(self, capture):
        self.capture = capture
        self.condition = Condition()
        self.frame = None
        self.closed = False
        self.finished = False
        self.thread = Thread(target=self._read, daemon=True)
        self.thread.start()

    def _read(self):
        try:
            while not self.closed:
                ok, frame = self.capture.read()
                if not ok:
                    break
                with self.condition:
                    self.frame = frame
                    self.condition.notify()
        finally:
            self.capture.release()
            with self.condition:
                self.finished = True
                self.condition.notify_all()

    def read(self):
        with self.condition:
            self.condition.wait_for(lambda: self.frame is not None or self.finished, timeout=6)
            frame = self.frame
            self.frame = None
            return frame is not None, frame

    def release(self):
        self.closed = True
        self.thread.join(timeout=6)
