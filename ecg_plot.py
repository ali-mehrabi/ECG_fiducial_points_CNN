import wfdb
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
import os
import numpy as np

# Replace '1' with the record ID you want to load
record_name = '1'      # example record
data_path = r"C:/Users/30060006/downloads/ecgdb/data/"

# Load the ECG record
record = wfdb.rdrecord(f'{data_path}{record_name}')

# Extract signal data and sampling frequency
signals = record.p_signal  # shape (samples, 12) for 12 leads
fs = record.fs             # sampling frequency (typically 500 Hz)

# Create a time vector (seconds)
time = [i/fs for i in range(signals.shape[0])]

# Plot a single lead (e.g., lead I)
'''plt.figure(figsize=(12, 4))
plt.plot(time, signals[:, 0])
plt.title(f'ECG Lead I – Record {record_name}')
plt.xlabel('Time (s)')
plt.ylabel('Amplitude (mV)')
plt.grid()
plt.show()'''

# To plot all 12 leads in one figure:
plt.figure(figsize=(12, 10))
for i in range(signals.shape[1]):
    plt.subplot(6, 2, i+1)
    plt.plot(time, signals[:, i])
    plt.title(f'Lead {record.sig_name[i]}')
    plt.xlabel('Time (s)')
    plt.tight_layout()
plt.show()

annotation = wfdb.rdann(os.path.join(data_path, record_name), 'i')

# Extract ECG signal and sampling frequency
signal = record.p_signal   # shape: (N, 12)
fs = record.fs

print(f"Sampling frequency: {fs} Hz")
print(signal)

ecg = record.p_signal[:,0]     # lead I
labels = np.zeros(len(ecg), dtype=np.int8)

for sample, symbol in zip(annotation.sample, annotation.symbol):
    if symbol == 'p':
        labels[sample] = 1
    elif symbol == 'N':
        labels[sample] = 2
    elif symbol == 't':
        labels[sample] = 3


RECORD = "1"          # record number (1–200)
LEAD = 0              # lead index (0 = Lead I)

# ========= LOAD SIGNAL =========
record = wfdb.rdrecord(data_path + RECORD)
annotation = wfdb.rdann(data_path + RECORD, 'i')

ecg = record.p_signal[:, LEAD]
fs = record.fs

# ========= MAP ANNOTATIONS =========
p_points = []
qrs_points = []
t_points = []

for sample, symbol in zip(annotation.sample, annotation.symbol):
    if symbol.lower() == 'p':
        p_points.append(sample)
    elif symbol == 'N':      # QRS complex
        qrs_points.append(sample)
    elif symbol.lower() == 't':
        t_points.append(sample)

p_points = np.array(p_points)
qrs_points = np.array(qrs_points)
t_points = np.array(t_points)

# ========= PLOT =========
plt.figure(figsize=(15,4))
plt.plot(ecg, linewidth=1)

# plot markers
plt.scatter(p_points, ecg[p_points], marker='o', s=30, label='P wave')
plt.scatter(qrs_points, ecg[qrs_points], marker='x', s=40, label='QRS')
plt.scatter(t_points, ecg[t_points], marker='s', s=30, label='T wave')

# annotate text labels above markers
for idx in p_points:
    plt.text(idx, ecg[idx] + 0.15, 'P', ha='center', fontsize=8)

for idx in qrs_points:
    plt.text(idx, ecg[idx] + 0.2, 'QRS', ha='center', fontsize=8)

for idx in t_points:
    plt.text(idx, ecg[idx] + 0.15, 'T', ha='center', fontsize=8)

plt.title(f"LUDB ECG Record {RECORD} with Fiducial Points")
plt.xlabel("Samples")
plt.ylabel("Amplitude")
plt.legend()
plt.tight_layout()
plt.show()

