import wfdb
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


record_path = r"C:\Users\devya\OneDrive\Desktop\biological_rhythm_characterization\data"

# Read the waveform directly from PhysioNet
record = wfdb.rdrecord(record_path)

print("\nAvailable signals:")
print(record.sig_name)

print("\nSampling frequency:")
print(record.fs)

print("\nNumber of samples:")
print(record.p_signal.shape[0])



df = pd.DataFrame(
    record.p_signal,
    columns=record.sig_name
)

# Create time column
df.insert(
    0,
    "Time [s]",
    np.arange(len(df)) / record.fs
)

print("\nOriginal columns:")
print(df.columns.tolist())

# ---------------------------------------------------
# Select required signals
# ---------------------------------------------------

required = ["II", "Pleth", "Resp", "V", "aVR"]

missing = [col for col in required if col not in df.columns]

if missing:
    print("\nMissing signals:", missing)
    print("Available:", df.columns.tolist())
    raise ValueError("Required signal(s) not found.")

df = df[
    ["Time [s]", "II", "Pleth", "Resp", "V", "aVR"]
]

# Rename columns exactly as required
df.rename(
    columns={
        "Pleth": "PLETH",
        "Resp": "RESP",
        "aVR": "AVR"
    },
    inplace=True
)

# ---------------------------------------------------
# Save CSV
# ---------------------------------------------------

output_file = "MIMIC_84248019_0013.csv"

df.to_csv(
    output_file,
    index=False
)

print("\nCSV created successfully:")
print(output_file)

print("\nFinal columns:")
print(df.columns.tolist())

print("\nFirst 10 rows:")
print(df.head(10))

# ---------------------------------------------------
# Plot signals
# ---------------------------------------------------

plt.figure(figsize=(14, 10))

plt.subplot(5, 1, 1)
plt.plot(df["Time [s]"], df["II"])
plt.ylabel("II")
plt.title("MIMIC-IV Physiological Signals")

plt.subplot(5, 1, 2)
plt.plot(df["Time [s]"], df["PLETH"])
plt.ylabel("PLETH")

plt.subplot(5, 1, 3)
plt.plot(df["Time [s]"], df["RESP"])
plt.ylabel("RESP")

plt.subplot(5, 1, 4)
plt.plot(df["Time [s]"], df["V"])
plt.ylabel("V")

plt.subplot(5, 1, 5)
plt.plot(df["Time [s]"], df["AVR"])
plt.ylabel("AVR")
plt.xlabel("Time [s]")

plt.tight_layout()
plt.show()