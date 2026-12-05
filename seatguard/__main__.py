"""Run with python -m seatguard."""

import argparse
import sys

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication, QMessageBox

from .ui import STYLE, Window


def main():
    parser = argparse.ArgumentParser(description="SeatGuard local computer vision project")
    parser.add_argument("--camera", type=int, default=0, help="Webcam device index")
    parser.add_argument("--demo", action="store_true", help="Show a labeled simulation without a camera")
    parser.add_argument("--testing", action="store_true", help="Open Testing & Results at launch")
    parser.add_argument("--sample-set", action="store_true", help="Run the four simulated comparison trials")
    parser.add_argument("--exit-after", type=float, default=0, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.sample_set and not args.demo:
        parser.error("--sample-set requires --demo")
    app = QApplication([sys.argv[0]])
    app.setApplicationName("SeatGuard")
    app.setStyle("Fusion")
    app.setStyleSheet(STYLE)
    try:
        window = Window(args.camera, args.demo, args.testing or args.sample_set, args.sample_set)
    except (OSError, ValueError) as error:
        QMessageBox.critical(None, "SeatGuard startup", str(error))
        return 1
    window.show()
    if args.exit_after > 0:
        QTimer.singleShot(round(args.exit_after * 1000), window.close)
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
