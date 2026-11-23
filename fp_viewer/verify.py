"""Read-only verification of the supplied example recordings."""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from .data import discover, pairing_candidates
from .pipeline import Pipeline
from .processing import Parameters


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    found = discover(args.root)
    if not found.recordings:
        raise SystemExit("No recordings found")
    for recording in found.recordings:
        candidates = pairing_candidates(recording, found.sessions)
        assert len(candidates) == 1, f"Ambiguous session: {recording.path}"
        for sweep in recording.sweeps:
            started = time.perf_counter()
            p = Pipeline().run(recording, sweep.name, candidates[0].path, Parameters())
            assert p.alignment.usable, p.alignment.reason
            assert np.all(np.isfinite(p.processed.envelope))
            assert np.all(p.processed.envelope > 0)
            cameras = []
            for camera in p.session.cameras:
                cap = cv2.VideoCapture(str(camera.path))
                try:
                    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                    assert cap.isOpened() and count == len(camera.host_times)
                    for fraction in (0, .5, .95):
                        cap.set(cv2.CAP_PROP_POS_FRAMES, int((count - 1) * fraction))
                        ok, image = cap.read()
                        assert ok and image.size
                    cameras.append({"channel": camera.channel, "frames": count, "harp_pulses": camera.pulse_count})
                finally:
                    cap.release()
            if recording.path.name == "MTH166_FP_1_0001.h5":
                assert len(p.raw.alignment_rises) == 42 and abs(p.raw.duration - 417.05445) < .001
                assert len(p.raw.syringe_intervals) == 0
            if recording.path.name == "MTH166_FP_1_0002.h5":
                assert len(p.raw.alignment_rises) == 47 and abs(p.raw.duration - 462.37225) < .001
                assert len(p.raw.syringe_intervals) == 0
            print(json.dumps({"h5": recording.path.name, "session": candidates[0].path.name,
                "duration_s": p.raw.duration, "alignment_pulses": len(p.raw.alignment_rises),
                "syringe_events": len(p.raw.syringe_intervals), "alignment": p.alignment.metadata(),
                "output_samples": len(p.processed.time_s), "cameras": cameras,
                "processing_and_checks_s": round(time.perf_counter() - started, 2)}, indent=2))


if __name__ == "__main__":
    main()
