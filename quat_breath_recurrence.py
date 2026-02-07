"""Runnable end-to-end quaternary recurrence demo."""

from quat.recurrence import run_quat_breath_recurrence


def main() -> None:
    report = run_quat_breath_recurrence(cycles=200, seed=11)
    print("QuatBreathRecurrence")
    print(f"cycles={report.cycles}")
    print(f"final_state={report.final_state}")
    print(f"safe_events={report.safe_events}")
    print(f"edge_events={report.edge_events}")
    print(f"contract_violations={report.contract_violations}")
    print(f"operons_written={report.operons_written}")


if __name__ == "__main__":
    main()
