"""
Live API probe -- run this ONCE on qBraid before any reservoir job.

Submits a trivial 2-qubit Bell circuit to the IonQ simulator through the qBraid
runtime and prints (1) that submission works and (2) the exact shape of the
result object, so the counts-parsing in backend.py can be confirmed/fixed against
the installed qbraid version. Costs ~nothing (simulator, 200 shots).

Usage:
    python probe_ionq.py            # IonQ simulator (free)
    python probe_ionq.py qpu        # IonQ Forte (small cost) -- only after sim works
"""
import sys as _sys, os as _os  # artemis_qrc path shim
_sys.path.insert(0, _os.path.join(_os.path.dirname(__file__), "..", "..", "src", "artemis_qrc"))
import sys
from qiskit import QuantumCircuit
from qbraid.runtime import QbraidProvider

SIM = "ionq:ionq:sim:simulator"
QPU = "ionq:ionq:qpu:forte-1"

dev_id = QPU if (len(sys.argv) > 1 and sys.argv[1] == "qpu") else SIM
print(f"device: {dev_id}")

provider = QbraidProvider()
print("provider OK; listing a few devices to confirm access:")
try:
    for d in provider.get_devices()[:5]:
        print("  ", d.id)
except Exception as e:
    print("  (get_devices not available:", e, ")")

device = provider.get_device(dev_id)
print("device status:", device.status())

qc = QuantumCircuit(2)
qc.h(0); qc.cx(0, 1)
qc.measure_all()

job = device.run(qc, shots=200)
print("job submitted; id:", getattr(job, "id", "n/a"))
result = job.result()
print("\n--- RESULT OBJECT INSPECTION (paste this back) ---")
print("type(result):", type(result))
print("dir(result):", [a for a in dir(result) if not a.startswith("_")])
# try the common accessors
for path in ["result.data.get_counts()", "result.measurement_counts()", "result.get_counts()"]:
    try:
        val = eval(path)
        print(f"OK  {path} -> {val}")
    except Exception as e:
        print(f"--  {path} FAILED: {e}")
