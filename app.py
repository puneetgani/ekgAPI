import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
from keras.models import load_model
import torch
import torch.nn as nn
import torch.nn.functional as F
import io
from matplotlib.backends.backend_pdf import PdfPages
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import StreamingResponse
import biobss
import wfdb
from wfdb import processing
import biobss.ecgtools

# Import necessary libraries for ECG processing
import biobss
from biosppy.signals import ecg
import wfdb
from wfdb import processing

app = FastAPI()

# Device configuration
device = 'cuda' if torch.cuda.is_available() else 'cpu'

# Class label mappings
class_labels = {0: 'N', 1: 'S', 2: 'V', 3: 'F', 4: 'Q'}

# Define model components (Adjusted to accept variable block_size)
class Head(nn.Module):
    def __init__(self, head_size, block_size):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.register_buffer('tril', torch.tril(torch.ones((block_size, block_size))))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x)
        q = self.query(x)
        wei = q @ k.transpose(-2, -1) * C**-0.5
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf'))
        wei = F.softmax(wei, dim=-1)
        wei = self.dropout(wei)
        v = self.value(x)
        out = wei @ v
        return out

class MultiHeadAttention(nn.Module):
    def __init__(self, num_heads, head_size, block_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size, block_size) for _ in range(num_heads)])
        self.proj = nn.Linear(n_embd, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        out = self.dropout(self.proj(out))
        return out

class FeedForward(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)

class Block(nn.Module):
    def __init__(self, block_size):
        super().__init__()
        head_size = n_embd // n_head
        self.sa = MultiHeadAttention(n_head, head_size, block_size)
        self.ffwd = FeedForward()
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x):
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x

class NewHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear1 = nn.Sequential(
            nn.Linear(n_embd, 1),
            nn.Dropout(dropout)
        )
        self.SigM1 = nn.Sigmoid()

    def forward(self, x):
        x = self.linear1(x)
        x = x[:, -1, :]
        x = self.SigM1(x)
        return x

class HeartGPTModel(nn.Module):
    def __init__(self, block_size):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        self.position_embedding_table = nn.Embedding(block_size, n_embd)
        self.blocks = nn.Sequential(*[Block(block_size) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = NewHead()

    def forward(self, idx):
        B, T = idx.shape
        tok_emb = self.token_embedding_table(idx)
        pos_emb = self.position_embedding_table(torch.arange(T, device=device))
        x = tok_emb + pos_emb
        x = self.blocks(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)
        return logits

# Function to apply biobss filter
def filter_ecg_signal(raw_ecg_data, sampling_rate):
    filtered_ecg = biobss.preprocess.filter_signal(
        raw_ecg_data,
        sampling_rate=sampling_rate,
        signal_type='ECG',
        method='pantompkins'
    )
    return filtered_ecg


# Function to detect R-peaks using wfdb
def detect_r_peaks_wfdb(ecg_data, fs):
    rpeaks = np.array([])

    # Split the ECG data into segments (if needed)
    segments = np.array_split(ecg_data, 6)  # Adjust the number of segments as appropriate

    for i, segment in enumerate(segments):
        # Pad the segment
        padded_segment = np.pad(segment, (100, 0), 'constant')
        # Detect peaks using xqrs_detect
        xqrs = processing.XQRS(sig=padded_segment, fs=fs)
        xqrs.detect()
        rpeaks_segment = xqrs.qrs_inds
        # Correct peaks
        rpeaks_segment = processing.correct_peaks(
            padded_segment,
            peak_inds=rpeaks_segment,
            search_radius=50,
            smooth_window_size=20,
            peak_dir='up'
        )
        # Adjust indices
        rpeaks_segment = np.unique(rpeaks_segment) - 100 + (i * len(segment))
        if len(rpeaks_segment) > 0:
            rpeaks = np.concatenate((rpeaks, rpeaks_segment))

    # Remove any negative indices and indices beyond the signal length
    rpeaks = rpeaks[(rpeaks > 0) & (rpeaks < len(ecg_data))]
    rpeaks = rpeaks.astype(int)
    return rpeaks

# Function to estimate signal quality and extract HRV features using biobss
def estimate_sqi_and_hrv(filtered_ecg, rpeaks, sampling_rate):
    result = {
        'N_cycles': len(rpeaks),
        'ecg_hr': np.nan,
        'ecg_hr_iqr': np.nan,
        'perc_usable': np.nan,
        'sqi_percentage': np.nan,
        'hrv_features': {}
    }

    if len(rpeaks) > 2:
        # Calculate differences between R-peaks
        r_diff = np.diff(rpeaks)
        r_diff = np.insert(r_diff, 0, 100)  # Insert 100 at the beginning

        # Filter out artifacts based on RR intervals
        rpeaks = rpeaks[r_diff > 50]  # Remove intervals less than 50 ms
        r_diff = np.diff(rpeaks)
        r_diff = np.insert(r_diff, 0, 100)
        valid_peaks = np.unique(
            np.concatenate([
                np.where(r_diff < 400)[0] - 1,
                np.where(r_diff < 400)[0]
            ])
        )
        valid_peaks = valid_peaks[valid_peaks >= 0]
        rpeaks = rpeaks[valid_peaks]

        if len(rpeaks) > 2:
            # Estimate signal quality using biobss
            ecg_info = biobss.ecgtools.sqa_ecg(
                ecg_sig=filtered_ecg,
                sampling_rate=sampling_rate,
                methods=['template'],
                peaks_locs=rpeaks
            )
            ecg_templates = np.array(ecg_info['Template matching'][0])
            percentage_good = np.mean(ecg_templates > 0.7)

            # Calculate heart rate and HRV features
            rr_intervals = np.diff(rpeaks) / sampling_rate * 1000  # Convert to ms
            hr_values = 60000 / rr_intervals  # Heart rate in bpm
            q3, q1 = np.percentile(hr_values, [75, 25])
            hr_iqr = q3 - q1
            hr_values_filtered = hr_values[(hr_values >= q1) & (hr_values <= q3)]
            ecg_hr = np.mean(hr_values_filtered)

            # HRV Feature extraction
            signal_length = len(filtered_ecg)
            hrv_features = biobss.hrvtools.get_hrv_features(
                sampling_rate=sampling_rate,
                signal_length=signal_length,
                signal_type='ECG',
                input_type='peaks',
                peaks_locs=rpeaks
            )

            result['ecg_hr'] = round(ecg_hr, 2)
            result['ecg_hr_iqr'] = round(hr_iqr, 2)
            result['perc_usable'] = round(100 * len(rpeaks) / np.ceil(ecg_hr / 2), 2)
            result['sqi_percentage'] = percentage_good
            result['hrv_features'] = hrv_features
            result['ecg_templates'] = ecg_templates
            result['hr_values'] = hr_values  # Include HR values for plotting

    return result, rpeaks

# Function to chunk ECG data into segments
def chunk_ecg_data(data, chunk_duration, fs):
    chunk_size = int(chunk_duration * fs)
    chunks = []
    indices = []
    for i in range(0, len(data), chunk_size):
        chunk = data[i:i+chunk_size]
        if len(chunk) < chunk_size:
            # Pad the last chunk with zeros if necessary
            padding = np.zeros(chunk_size - len(chunk))
            chunk = np.concatenate([chunk, padding])
        chunks.append(chunk)
        indices.append((i, min(i+chunk_size, len(data))))
    return chunks, indices

# Tokenization function
def tokenize_biosignal(chunk):
    data_min = np.min(chunk)
    data_max = np.max(chunk)
    data_scaled = (chunk - data_min) / (data_max - data_min) if data_max != data_min else chunk - data_min
    data_scaled *= 100
    data_rounded = np.round(data_scaled)
    return data_rounded.astype(int)

# Function to plot ECG with annotations and return PDF buffer
def plot_ecg_with_graph_paper(ecg_data, rpeaks, predicted_classes, probabilities, indices_original, filename, sampling_rate, sqi_hrv_result):
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.lines import Line2D

    class_labels = {0: 'N', 1: 'S', 2: 'V', 3: 'F', 4: 'Q'}

    pdf_buffer = io.BytesIO()
    pdf = PdfPages(pdf_buffer)

    average_prob = sum(probabilities) / len(probabilities) if probabilities else 0.0

    # ========================================
    # Add HRV Analysis Information to the PDF
    # ========================================

    fig_summary, ax_summary = plt.subplots(figsize=(7, 9))

    # Hide axes
    ax_summary.axis('off')

    # Mapping of full names to keys in hrv_features
    hrv_params = [
        ('Mean of NNI', 'mean_nni'),
        ('SDNN (Standard Deviation of NNI)', 'sdnn'),
        ('RMSSD', 'rmssd'),
        ('SDSD', 'sdsd'),
        ('NNI 50', 'nni_50'),
        ('pNNI 50 (%)', 'pnni_50'),
        ('NNI 20', 'nni_20'),
        ('pNNI 20 (%)', 'pnni_20'),
        ('CVNNI (Coefficient of Variation of NNI)', 'cvnni'),
        ('CVSD (Coefficient of Variation of RMSSD)', 'cvsd'),
        ('Median of NNI', 'median_nni'),
        ('Range of NNI', 'range_nni'),
        ('Mean Heart Rate', 'mean_hr'),
        ('Minimum Heart Rate', 'min_hr'),
        ('Maximum Heart Rate', 'max_hr'),
        ('Standard Deviation of HR', 'std_hr'),
        ('MAD of NNI (Mean Absolute Deviation)', 'mad_nni'),
        ('MCV of NNI (Median Coefficient of Variation)', 'mcv_nni'),
        ('IQR of NNI (Interquartile Range)', 'iqr_nni'),
        ('VLF Power', 'vlf'),
        ('LF Power', 'lf'),
        ('HF Power', 'hf'),
        ('LF/HF Ratio', 'lf_hf_ratio'),
        ('Total Power', 'total_power'),
        ('LF Norm (LFnu)', 'lfnu'),
        ('HF Norm (HFnu)', 'hfnu'),
        ('Ln LF', 'lnLF'),
        ('Ln HF', 'lnHF'),
        ('VLF Peak', 'vlf_peak'),
        ('LF Peak', 'lf_peak'),
        ('HF Peak', 'hf_peak'),
        ('SD1', 'SD1'),
        ('SD2', 'SD2'),
        ('SD2/SD1 Ratio', 'SD2_SD1'),
        ('CSI (Cardiac Sympathetic Index)', 'CSI'),
        ('CVI (Cardiac Vagal Index)', 'CVI'),
        ('Modified CSI', 'CSI_modified'),
        ('Approximate Entropy (ApEn)', 'ApEn'),
        ('Sample Entropy (SampEn)', 'SampEn')
    ]

    # Create the table data
    table_data = []

    for full_name, key in hrv_params:
        value = sqi_hrv_result['hrv_features'].get(key, np.nan)
        if isinstance(value, (int, float, np.float64, np.float32)):
            value_formatted = f"{value:.4f}"
        else:
            value_formatted = str(value)
        table_data.append([full_name, value_formatted])

    # Add SQI information
    sqi_percentage = f"{sqi_hrv_result['sqi_percentage'] * 100:.2f}%"
    average_hr = f"{sqi_hrv_result['ecg_hr']:.4f} bpm"
    hr_iqr = f"{sqi_hrv_result['ecg_hr_iqr']:.4f} bpm"

    # Add these to the table
    table_data.extend([
        ['Signal Quality Index (SQI)', sqi_percentage],
        ['Average Heart Rate', average_hr],
        ['Heart Rate IQR', hr_iqr]
    ])

    # Create the table
    table = ax_summary.table(cellText=table_data, colLabels=['HRV Parameter', 'Value'], loc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.5)

    # Make parameter names bold
    for (row, col), cell in table.get_celld().items():
        if col == 0 and row > 0:
            cell.get_text().set_weight('bold')
        if row == 0:
            cell.get_text().set_weight('bold')
            cell.set_facecolor('#d3d3d3')  # Header background color

    # Adjust cell alignment
    for key, cell in table.get_celld().items():
        cell.set_edgecolor('black')
        cell.set_linewidth(0.5)
        if key[1] == 1:
            cell._loc = 'right'

    # Set title
    ax_summary.set_title(f"HRV Analysis for {filename}", fontsize=16, weight='bold', pad=20)

    pdf.savefig(fig_summary)
    plt.close(fig_summary)

    # ========================================
    # Plot Heart Rate Variation Graph
    # ========================================

    fig_hrv, ax_hrv = plt.subplots(figsize=(15, 6))
    rr_intervals = np.diff(rpeaks) / sampling_rate  # RR intervals in seconds
    hr_values = 60 / rr_intervals  # Heart rate in bpm

    # Plot HR values
    ax_hrv.plot(rpeaks[1:] / sampling_rate, hr_values, marker='o', linestyle='-', color='green')
    ax_hrv.set_title('Heart Rate Variation')
    ax_hrv.set_xlabel('Time (s)')
    ax_hrv.set_ylabel('Heart Rate (bpm)')
    ax_hrv.grid(True)

    pdf.savefig(fig_hrv)
    plt.close(fig_hrv)

    # ========================================
    # Plot ECG Signal with Annotations
    # ========================================

    # Determine the number of chunks for plotting (e.g., 10-second windows)
    plot_chunk_duration = 10  # seconds
    plot_chunk_size = int(sampling_rate * plot_chunk_duration)

    num_plot_chunks = int(np.ceil(len(ecg_data) / plot_chunk_size))

    for i in range(num_plot_chunks):
        start_idx = i * plot_chunk_size
        end_idx = min((i + 1) * plot_chunk_size, len(ecg_data))

        fig, ax = plt.subplots(figsize=(15, 6))

        x_data = np.arange(start_idx, end_idx) / sampling_rate  # Convert to seconds
        y_data = ecg_data[start_idx:end_idx]

        # Plot ECG data
        ax.plot(x_data, y_data, label='ECG Signal', color='black')

        # Plot R-peaks
        rpeaks_in_chunk = rpeaks[(rpeaks >= start_idx) & (rpeaks < end_idx)]
        ax.scatter(rpeaks_in_chunk / sampling_rate, ecg_data[rpeaks_in_chunk.astype(int)], color='red', label='R-peaks')

        # Annotate predicted classes and template scores
        for rpeak_idx in rpeaks_in_chunk:
            idx_in_rpeaks = np.where(rpeaks == rpeak_idx)[0][0]
            if idx_in_rpeaks < len(predicted_classes):
                predicted_class = predicted_classes[idx_in_rpeaks]
                ax.text(rpeak_idx / sampling_rate, ecg_data[int(rpeak_idx)] + 0.05 * np.ptp(y_data),
                        f'{class_labels[predicted_class]}', color='blue', fontsize=12, weight='bold', ha='center')
            # Annotate template score
            if 'ecg_templates' in sqi_hrv_result and idx_in_rpeaks < len(sqi_hrv_result['ecg_templates']):
                template_score = sqi_hrv_result['ecg_templates'][idx_in_rpeaks]
                ax.text(rpeak_idx / sampling_rate, ecg_data[int(rpeak_idx)] - 0.05 * np.ptp(y_data),
                        f'Score: {template_score:.2f}', color='purple', fontsize=10, ha='center')

        # Draw vertical lines at chunk boundaries and annotate AF probabilities
        for idx_chunk, (chunk_start_idx_orig, chunk_end_idx_orig) in enumerate(indices_original):
            if chunk_start_idx_orig >= start_idx and chunk_start_idx_orig < end_idx:
                # Draw vertical line at chunk boundary
                ax.axvline(x=chunk_start_idx_orig / sampling_rate, color='black', linestyle='--', alpha=0.5)
                # Annotate AF probability at the middle of the chunk
                mid_idx_orig = (chunk_start_idx_orig + chunk_end_idx_orig) // 2
                if mid_idx_orig >= start_idx and mid_idx_orig < end_idx:
                    text_y = np.max(y_data) + 0.1 * np.ptp(y_data)
                    ax.text(mid_idx_orig / sampling_rate, text_y, f"AF Prob: {probabilities[idx_chunk]:.2f}", color='black', fontsize=12, ha='center')

        # Grid settings similar to ECG graph paper
        major_ticks_x = np.arange(start_idx / sampling_rate, end_idx / sampling_rate, 0.2)  # Major ticks every 0.2 seconds
        minor_ticks_x = np.arange(start_idx / sampling_rate, end_idx / sampling_rate, 0.04)  # Minor ticks every 0.04 seconds

        amplitude_range = np.max(y_data) - np.min(y_data)
        if amplitude_range == 0:
            amplitude_range = 1  # To avoid division by zero
        major_ticks_y = np.arange(np.floor(np.min(y_data)), np.ceil(np.max(y_data)), amplitude_range / 5)
        minor_ticks_y = np.arange(np.floor(np.min(y_data)), np.ceil(np.max(y_data)), amplitude_range / 25)

        ax.set_xticks(major_ticks_x)
        ax.set_xticks(minor_ticks_x, minor=True)
        ax.set_yticks(major_ticks_y)
        ax.set_yticks(minor_ticks_y, minor=True)

        # Grid appearance
        ax.grid(which='both', color='#C08081', linestyle='-', linewidth=0.5)
        ax.grid(which='major', color='#F88E90', linestyle='-', linewidth=1)
        ax.set_facecolor('#FFF2F2')

        # Adjust title and labels
        if i == 0:
            ax.set_title(
                f'Filename: {filename}\n'
                f'$\\mathbf{{Average\\ AF\\ Probability:\\ {average_prob:.4f}}}$',
                fontsize=14
            )

        ax.set_xlabel('Time (s)')
        ax.set_ylabel('Amplitude')

        # Create custom legend entries
        custom_lines = [
            Line2D([0], [0], color='black', lw=2),  # ECG Signal
            Line2D([0], [0], marker='o', color='w', markerfacecolor='red', markersize=8),  # R-peaks
            Line2D([0], [0], color='blue', lw=2),  # Predicted Classes
            Line2D([0], [0], color='purple', lw=2),  # Template Scores
            Line2D([0], [0], color='black', lw=2, linestyle='--')  # Chunk Boundaries
        ]

        ax.legend(custom_lines, ['ECG Signal', 'R-peaks', 'Predicted Classes', 'Template Scores', 'Chunk Boundaries'], loc='upper right')

        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

    pdf.close()
    pdf_buffer.seek(0)
    return pdf_buffer

@app.on_event("startup")
def load_models():
    global model_beat
    global model_AF
    global device
    global n_embd, n_head, n_layer, dropout, vocab_size

    # Model parameters
    n_embd = 64
    n_head = 8
    n_layer = 8
    dropout = 0.2
    vocab_size = 101  # For ECG

    # Load the trained Keras model
    model_beat = load_model(r"best_beat_model.keras")  # Update with your Keras model path

    # Load the PyTorch model (we'll initialize it later with the correct block_size)
    global model_AF_state_dict
    model_path_AF = r"ECGPT_AF_1k_iters.pth"
    model_AF_state_dict = torch.load(model_path_AF, map_location=device)

def process_ecg_data(ecg_data, fs, filename='ECG_Signal'):
    global model_beat
    global model_AF
    global class_labels
    global model_AF_state_dict

    # Ensure ECG data is 30 seconds
    expected_length = int(30 * fs)
    if len(ecg_data) > expected_length:
        ecg_data = ecg_data[:expected_length]
    elif len(ecg_data) < expected_length:
        padding = np.zeros(expected_length - len(ecg_data))
        ecg_data = np.concatenate([ecg_data, padding])

    # Convert ECG data to numpy array if not already
    ecg_data = np.array(ecg_data)

    # Apply biobss filter
    filtered_ecg = filter_ecg_signal(ecg_data, sampling_rate=fs)

    # Detect R-peaks using wfdb
    rpeaks = detect_r_peaks_wfdb(filtered_ecg, fs)

    if len(rpeaks) < 3:
        return None, "Not enough R-peaks detected."

    # Estimate SQI and extract HRV features
    sqi_hrv_result, rpeaks = estimate_sqi_and_hrv(filtered_ecg, rpeaks, sampling_rate=fs)

    # Beat Classification
    beats = []
    for idx, rpeak in enumerate(rpeaks):
        if idx == 0 or idx == len(rpeaks) - 1:
            continue  # Skip the first and last R-peaks

        # Extract heartbeat
        start_idx = int(rpeaks[idx - 1])
        end_idx = int(rpeak + 0.2 * fs) if rpeak + 0.2 * fs < len(filtered_ecg) else len(filtered_ecg)
        heartbeat = filtered_ecg[start_idx:end_idx]

        # Normalize
        heartbeat = (heartbeat - heartbeat.min()) / heartbeat.ptp() if heartbeat.ptp() != 0 else heartbeat - heartbeat.min()

        # Resample to 125 Hz (Model expects 125 Hz)
        newsize = int((heartbeat.size * 125 / fs) + 0.5)
        heartbeat = signal.resample(heartbeat, newsize)

        # Pad or truncate to 186 samples
        if heartbeat.size > 186:
            heartbeat = heartbeat[:186]
        else:
            heartbeat = np.pad(heartbeat, (0, 186 - heartbeat.size), 'constant')

        beats.append(heartbeat)

    if not beats:
        return None, "No beats detected."

    beats = np.array(beats, dtype=float).reshape(-1, 186, 1)
    predictions = model_beat.predict(beats)
    predicted_classes = np.argmax(predictions, axis=1)

    # AF Detection
    # Resample to 100 Hz (Model expects 100 Hz)
    fs_resampled = 100
    ecg_data_downsampled = signal.resample(filtered_ecg, int(len(filtered_ecg) * fs_resampled / fs))

    # Set block_size based on desired chunk duration (e.g., 5 seconds)
    chunk_duration = 5  # seconds
    block_size = int(chunk_duration * fs_resampled)

    # Initialize the model with the correct block_size
    model_AF = HeartGPTModel(block_size)
    model_AF.load_state_dict(model_AF_state_dict)
    model_AF.to(device)
    model_AF.eval()

    # Process ECG data for AF detection
    chunks, indices = chunk_ecg_data(ecg_data_downsampled, chunk_duration, fs_resampled)
    probabilities = []

    for chunk in chunks:
        tokens = tokenize_biosignal(chunk)
        tokens_tensor = torch.tensor(tokens, dtype=torch.long, device=device).unsqueeze(0)
        with torch.no_grad():
            prob = model_AF(tokens_tensor)
            prob_value = prob.item()
            probabilities.append(prob_value)

    # Map chunk indices from downsampled data to original data
    downsample_factor = len(filtered_ecg) / len(ecg_data_downsampled)
    indices_original = [(int(start_idx * downsample_factor), int(end_idx * downsample_factor)) for start_idx, end_idx in indices]

    # Plot ECG
    pdf_buffer = plot_ecg_with_graph_paper(
        ecg_data=filtered_ecg,
        rpeaks=rpeaks,
        predicted_classes=predicted_classes,
        probabilities=probabilities,
        indices_original=indices_original,
        filename=filename,
        sampling_rate=fs,
        sqi_hrv_result=sqi_hrv_result
    )

    # Return the PDF buffer and None (no error)
    return pdf_buffer, None

@app.post("/process_ecg")
async def process_ecg(
    ecg_file: UploadFile = File(...),
    sampling_rate: float = Form(...)
):
    try:
        if sampling_rate is None:
            raise ValueError("Sampling rate must be provided.")

        # Read ECG data from uploaded file
        content = await ecg_file.read()
        ecg_data = np.loadtxt(io.StringIO(content.decode()))

        # Process ECG data
        pdf_buffer, error = process_ecg_data(ecg_data, fs=sampling_rate, filename=ecg_file.filename)

        if error:
            return {"error": error}

        # Return the PDF as a streaming response
        return StreamingResponse(
            pdf_buffer,
            media_type="application/pdf",
            headers={"Content-Disposition": f"attachment;filename={ecg_file.filename}_output.pdf"}
        )
    except Exception as e:
        # Log the exception
        import traceback
        traceback.print_exc()

        # Return the error message
        return {"error": str(e)}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)