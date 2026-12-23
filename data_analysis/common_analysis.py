from pathlib import Path
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
META_PATH = ROOT / 'split' / 'metadata_all_files.csv'
DATA_ROOT = ROOT / 'data_play' / 'Data Sets'
TOP4_CHANNELS_1B = [3, 8, 7, 10]
TOP4_CHANNELS_0B = [i-1 for i in TOP4_CHANNELS_1B]
SENSOR_GROUPS = {"sensor_3_far": [0,1,2,3], "sensor_2_middle": [4,5,6,7], "sensor_1_near": [8,9,10,11]}
def load_meta():
    if META_PATH.is_file():
        return pd.read_csv(META_PATH)
    # Clean checkouts regenerate metadata from the dataset README.
    return pd.read_csv(ROOT / "split" / "rebuilt" / "metadata_all_files.csv")
def meta_to_path(row): return DATA_ROOT / row['experiment_folder'] / f"{row['file_name']}.csv"
def load_csv(path):
    df = pd.read_csv(path, sep=';')
    return df, df.to_numpy(dtype=float)
def load_all_data():
    meta = load_meta(); files=[]
    for _, row in meta.iterrows():
        df, arr = load_csv(meta_to_path(row))
        files.append({'file_name': row['file_name'], 'folder': row['experiment_folder'], 'label_known': bool(row['label_known']), 'label': int(row['label']), 'columns': list(df.columns), 'array': arr})
    return meta, files
def load_labeled_equal_length():
    meta, files = load_all_data(); labeled=[f for f in files if f['label_known']]; present=[f for f in labeled if f['label']==1]; absent=[f for f in labeled if f['label']==0]
    columns = labeled[0]['columns']; present_stack=np.stack([f['array'] for f in present], axis=0); absent_stack=np.stack([f['array'] for f in absent], axis=0)
    return labeled, present, absent, columns, present_stack, absent_stack
def rms(x): x=np.asarray(x); return float(np.sqrt(np.mean(np.square(x))))
def fft_power_stats(x):
    x=np.asarray(x, dtype=float); x=x-x.mean(); spec=np.fft.rfft(x); power=(np.abs(spec)**2)/max(len(x),1); freq=np.fft.rfftfreq(len(x), d=1.0)
    total_power=float(power.sum()); dom_idx=int(np.argmax(power)); dom_freq=float(freq[dom_idx]); centroid=float((freq*power).sum()/(power.sum()+1e-12))
    return freq, power, total_power, dom_freq, centroid
def hilbert_envelope(x):
    x=np.asarray(x, dtype=float); n=len(x); X=np.fft.fft(x); h=np.zeros(n)
    if n%2==0: h[0]=1; h[n//2]=1; h[1:n//2]=2
    else: h[0]=1; h[1:(n+1)//2]=2
    analytic=np.fft.ifft(X*h); return np.abs(analytic)
def file_feature_vector(arr, channels=None):
    if channels is None: channels=list(range(arr.shape[1]))
    feats=[]
    for i in channels:
        x=arr[:,i]; _,_,total_power,dom_freq,centroid=fft_power_stats(x)
        feats.extend([float(np.mean(x)),float(np.std(x)),float(np.min(x)),float(np.max(x)),rms(x),float(np.mean(np.abs(x))),float(np.max(np.abs(x))),float(np.ptp(x)),total_power,dom_freq,centroid])
    for idx,i in enumerate(channels):
        for j in channels[idx+1:]:
            corr=np.corrcoef(arr[:,i],arr[:,j])[0,1]; feats.append(float(np.nan_to_num(corr)))
    return np.asarray(feats, dtype=float)
def build_feature_matrix(labeled_files, channels=None):
    X=[]; y=[]; names=[]; folders=[]
    for f in labeled_files:
        X.append(file_feature_vector(f['array'], channels=channels)); y.append(f['label']); names.append(f['file_name']); folders.append(f['folder'])
    return np.vstack(X), np.asarray(y), names, folders

# Human-readable channel order for plots:
# Sensor 1 first, then Sensor 2, then Sensor 3. Inside each sensor: X, Y1, Y2, Z.
CHANNEL_ORDER = [
    "Sensor 1 (near), X", "Sensor 1 (near), Y1", "Sensor 1 (near), Y2", "Sensor 1 (near), Z",
    "Sensor 2 (middle), X", "Sensor 2 (middle), Y1", "Sensor 2 (middle), Y2", "Sensor 2 (middle), Z",
    "Sensor 3 (far), X", "Sensor 3 (far), Y1", "Sensor 3 (far), Y2", "Sensor 3 (far), Z",
]

def ordered_channels(columns):
    columns = list(columns)
    known = [ch for ch in CHANNEL_ORDER if ch in columns]
    extra = [ch for ch in columns if ch not in known]
    return known + extra

def channel_order_index(channel):
    order = {ch: i for i, ch in enumerate(CHANNEL_ORDER)}
    return order.get(channel, len(order))

def channel_order_indices(columns):
    columns = list(columns)
    return [columns.index(ch) for ch in ordered_channels(columns)]
