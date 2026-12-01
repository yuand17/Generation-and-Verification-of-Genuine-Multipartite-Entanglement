"""Recover the two-setting witness from archived data or a completed simulator run."""

import argparse
import json
import math
from pathlib import Path


DEFAULT_DATA = Path(__file__).resolve().parents[1] / "data"
CHANNELS = {
    "None": ("before_readout", "after_readout"),
    "Exact": ("before_readout", "after_readout", "exact"),
    "Approx": ("before_readout", "after_readout", "approximate"),
    "Both": ("before_readout", "after_readout", "exact", "approximate"),
}


def final_checkpoint(path, width, shots, legacy=True):
    """Read snapshots with one scalar per line, rejecting incomplete or appended runs."""
    values = []
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        try:
            value = float(line)
        except ValueError as exc:
            raise ValueError(f"{path}:{lineno}: expected one number") from exc
        if not math.isfinite(value):
            raise ValueError(f"{path}:{lineno}: expected a finite number")
        values.append(value)

    # The historical writer additionally emitted an initial zero-shot snapshot.
    snapshots = (shots + 999) // 1000 + int(legacy)
    if len(values) != width * snapshots or (legacy and values[:width] != [0] * width):
        raise ValueError(
            f"{path}: expected one run with {snapshots} snapshots of width {width}, "
            f"found {len(values)} scalars"
        )
    return values[-width:]


def analyze(directory, qubits=None, mode=None):
    metadata = directory / "run.json"
    legacy = not metadata.exists()
    if legacy:
        qubits = 4 if qubits is None else qubits
        mode = "Both" if mode is None else mode
        shots = qubits * 3000
    else:
        run = json.loads(metadata.read_text(encoding="utf-8"))
        if not isinstance(run, dict) or run.get("schema_version") != 1:
            raise ValueError(f"{metadata}: expected simulator metadata schema version 1")
        if qubits is not None and qubits != run.get("qubits"):
            raise ValueError("--qubits differs from run.json")
        if mode is not None and mode != run.get("mode"):
            raise ValueError("--mode differs from run.json")
        qubits, mode, shots = (run.get(k) for k in ("qubits", "mode", "shots_per_setting"))
    if type(qubits) is not int or not (2 <= qubits <= 50 and qubits % 2 == 0):
        raise ValueError("the simulator supports even qubit counts from 2 to 50")
    if not isinstance(mode, str) or mode not in CHANNELS:
        raise ValueError("expected correction mode Both, Exact, Approx or None")
    if type(shots) is not int or shots < 1:
        raise ValueError("shots_per_setting must be a positive integer")
    channels = CHANNELS[mode]
    even, odd = (
        final_checkpoint(
            directory / f"1D_cluster_state_n={qubits}_{parity}mod2_{mode}.csv",
            len(channels),
            shots,
            legacy,
        )
        for parity in (0, 1)
    )
    estimates = {}
    for channel, p_even, p_odd in zip(channels, even, odd):
        projector_sum = p_even + p_odd
        estimates[channel] = {
            "p_even": p_even,
            "p_odd": p_odd,
            "fidelity_lower_bound_estimate": projector_sum - 1.0,
            "witness_estimate": 1.5 - projector_sum,
        }
    return {
        "qubits": qubits,
        "shots_per_setting": shots,
        "correction_mode": mode,
        "estimates": estimates,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--qubits", type=int, help="default: run.json, or 4 for historical data")
    parser.add_argument("--mode", choices=CHANNELS, help="default: run.json, or Both for historical data")
    parser.add_argument("--json", action="store_true", help="print machine-readable estimates")
    args = parser.parse_args()
    try:
        result = analyze(args.data_dir, args.qubits, args.mode)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"error: {exc}\n")
    if args.json:
        print(json.dumps(result, indent=2, allow_nan=False))
        return
    print(f"{result['qubits']} qubits, {result['shots_per_setting']} shots per setting, "
          f"{result['correction_mode']} mode")
    print(f"{'channel':<18}{'P_even':>11}{'P_odd':>11}{'F_lower':>11}{'W':>11}")
    for channel, row in result["estimates"].items():
        print(
            f"{channel:<18}{row['p_even']:11.6f}{row['p_odd']:11.6f}"
            f"{row['fidelity_lower_bound_estimate']:11.6f}{row['witness_estimate']:11.6f}"
        )
    if "approximate" in result["estimates"]:
        print("The approximate correction can bias both F_lower and W.")


if __name__ == "__main__":
    main()
