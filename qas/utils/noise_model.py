import pandas as pd
from qiskit_aer.noise import NoiseModel, depolarizing_error, ReadoutError


def build_custom_noise_model(csv_path, active_qubits):
    """Build a Qiskit Aer NoiseModel from an IBM calibration CSV.

    Restricted to the physical qubits in active_qubits.
    """
    df = pd.read_csv(csv_path)

    df = df[df["Qubit"].isin(active_qubits)]

    noise_model = NoiseModel()

    for _, row in df.iterrows():
        q_idx = int(row["Qubit"])

        # The SX error rate stands in for all single-qubit rotations
        sx_error_rate = row["sqrt(x) (sx) error"]
        if pd.notna(sx_error_rate) and sx_error_rate > 0:
            error_1q = depolarizing_error(sx_error_rate, 1)
            noise_model.add_quantum_error(error_1q, ["rx", "ry", "rz", "h", "sx", "x"], [q_idx])

        if pd.notna(row["Prob meas0 prep1"]) and pd.notna(row["Prob meas1 prep0"]):
            p10 = row["Prob meas1 prep0"]  # P(measure 1 | prepared 0)
            p01 = row["Prob meas0 prep1"]  # P(measure 0 | prepared 1)

            # [[P(0|0), P(1|0)], [P(0|1), P(1|1)]]
            ro_probabilities = [[1 - p10, p10], [p01, 1 - p01]]
            ro_error = ReadoutError(ro_probabilities)
            noise_model.add_readout_error(ro_error, [q_idx])

        cz_errors_str = row["CZ error"]
        if pd.notna(cz_errors_str) and isinstance(cz_errors_str, str):
            # CSV format is "target1:error1;target2:error2"
            connections = cz_errors_str.split(";")
            for conn in connections:
                if ":" in conn:
                    target_str, err_str = conn.split(":")
                    target_idx = int(target_str)

                    # Only wire up the link if its target is also in the active subset
                    if target_idx in active_qubits:
                        cz_error_rate = float(err_str)
                        error_2q = depolarizing_error(cz_error_rate, 2)

                        # cx is included alongside cz so the model applies either way
                        noise_model.add_quantum_error(error_2q, ["cz", "cx"], [q_idx, target_idx])

    return noise_model


if __name__ == "__main__":
    csv_path = "notebooks/ibm_kingston_calibrations_2026-07-20T17_27_44Z.csv"

    active_physical_qubits = [0, 1, 2]

    noise_model = build_custom_noise_model(csv_path, active_physical_qubits)

    print("Extracted noise model:")
    print(noise_model)
