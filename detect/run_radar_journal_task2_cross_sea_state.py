"""Task 2 forecasting-residual detection on SDRDSP target range cells."""

import sys

from radar_journal_all_model_runner import run_task


if __name__ == "__main__":
    arguments = list(sys.argv[1:])
    if "--output-root" not in arguments:
        arguments.extend(["--output-root", "detect/lstm_os_results"])
    raise SystemExit(run_task("run_radar_journal_task2_cross_sea_state.py", arguments))
