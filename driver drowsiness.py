"""Launch the Driver Guard drowsiness-monitoring application."""

from __future__ import annotations

import argparse
import logging

from dashboard import run_application, run_camera_smoke_test


def main() -> int:
    parser = argparse.ArgumentParser(description="Driver Guard drowsiness-monitoring dashboard.")
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Open the dashboard with simulated scenarios instead of accessing the webcam.",
    )
    parser.add_argument(
        "--capture-demo-screenshots",
        action="store_true",
        help="Capture five clearly labelled demo screenshots, then exit.",
    )
    parser.add_argument(
        "--camera-smoke-test",
        action="store_true",
        help="Check the webcam and run a short real MediaPipe landmark-detection sample.",
    )
    args = parser.parse_args()

    if args.camera_smoke_test:
        logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
        return run_camera_smoke_test()

    if args.capture_demo_screenshots:
        args.demo = True
    run_application(demo_mode=args.demo, capture_screenshots=args.capture_demo_screenshots)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
