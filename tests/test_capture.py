import unittest

from fall_detection.capture import LatestFrameCapture


class LatestFrameTests(unittest.TestCase):
    def test_latest_frame_replaces_older_frames(self):
        class Source:
            released = False
            frames = iter([(True, "old"), (True, "new"), (False, None)])

            def read(self):
                return next(self.frames)

            def release(self):
                self.released = True

        source = Source()
        capture = LatestFrameCapture(source)
        capture.thread.join(1)
        self.assertEqual(capture.read(), (True, "new"))
        self.assertEqual(capture.read(), (False, None))
        capture.release()
        self.assertTrue(source.released)


if __name__ == "__main__":
    unittest.main()
