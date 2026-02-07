"""QuatBreathRecurrence — End-to-end self-healing recurrence demo.

Shows full quaternary flow: input quats → conductances → MVM → output quats → new operon.
Checksums validated every cycle.  Under noise, edge events snap back; out-of-window flags
CONTRACT_VIOLATION.  Zero hidden float conversions in the data path.
"""

from quat.recurrence import run_quat_breath_recurrence


def main() -> None:
    print("=" * 72)
    print("QuatBreathRecurrence — self-healing recurrence demo")
    print("=" * 72)

    report = run_quat_breath_recurrence(
        cycles=1000,
        seed=42,
        programming_sigma=0.015,
        read_sigma=0.015,
        drift_rate=0.0,
        verbose=False,
    )

    print(f"\ncycles            = {report.cycles}")
    print(f"final_state       = {report.final_state}")
    print(f"safe_events       = {report.safe_events}")
    print(f"edge_events       = {report.edge_events}")
    print(f"contract_violations = {report.contract_violations}")
    print(f"symbol_errors     = {report.symbol_errors}")
    print(f"operons_written   = {report.operons_written}")

    # Show first 5 and last 5 cycle logs
    print("\n--- First 5 cycles ---")
    for log in report.logs[:5]:
        print(
            f"  [{log.cycle:4d}] in={log.input_quats} → out={log.output_quats} "
            f"events={[e.value for e in log.events]} chk={log.checksum_valid}"
        )

    print("\n--- Last 5 cycles ---")
    for log in report.logs[-5:]:
        print(
            f"  [{log.cycle:4d}] in={log.input_quats} → out={log.output_quats} "
            f"events={[e.value for e in log.events]} chk={log.checksum_valid}"
        )

    # Verify acceptance criteria
    all_checksums_valid = all(log.checksum_valid for log in report.logs)
    print(f"\nAll checksums valid every cycle: {all_checksums_valid}")
    print(f"Zero symbol errors: {report.symbol_errors == 0}")
    print("=" * 72)

    if report.symbol_errors > 0:
        raise SystemExit(
            f"FAIL: {report.symbol_errors} contract violations in {report.cycles} cycles"
        )
    if not all_checksums_valid:
        raise SystemExit("FAIL: some checksums invalid")
    print("PASS: 1000-cycle self-healing recurrence with zero symbol errors")


if __name__ == "__main__":
    main()
