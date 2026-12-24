import os
import queue
from collections import deque
import numpy as np
import sounddevice as sd
from scipy.signal import butter, sosfilt, sosfilt_zi
from scipy.io import wavfile

#  SIGNAL PROCESSING & WINDOW PARAMETERS
FS = 48000                      # Native sampling frequency (Hz)
CHANNELS = 2                    # 2-channel stereo hardware format
BLOCK_DURATION_MS = 5           # Short 5 ms window for shock pulse detection
N_BLOCK = int(FS * (BLOCK_DURATION_MS / 1000.0))  # 240 samples per block

PRE_BLOCKS = 2                  # 10 ms pre-trigger buffer (2 blocks)
POST_BLOCKS = 18                # 90 ms post-trigger capture (18 blocks)
TOTAL_BLOCKS = PRE_BLOCKS + POST_BLOCKS  # 20 blocks = 100 ms (4800 samples)
COOLDOWN_BLOCKS = 60            # 300 ms debounce lockout (60 blocks)

# Pre-Filter: 2nd-Order Butterworth Bandpass (110 Hz - 10 kHz)
LOWCUT = 110.0       
HIGHCUT = 10000.0    
FILTER_ORDER = 2

# Short-Time Energy (STE) Multiplier
ENERGY_MULTIPLIER = 20.0

# State Machine Constants
STATE_LISTENING = 0
STATE_CAPTURING = 1
STATE_COOLDOWN = 2

def design_bandpass_filter():
    sos = butter(
        FILTER_ORDER,
        [LOWCUT, HIGHCUT],
        btype="bandpass",
        fs=FS,
        output="sos")
    zi = sosfilt_zi(sos) * 0.0
    return sos, zi

def calibrate_energy_threshold(sos, duration_sec=1.5):
    print(f"\n[CALIBRATING] Measuring baseline room energy for {duration_sec:.1f}s...")
    print("              Keep the table untouched.")
    
    n_samples = int(FS * duration_sec)
    raw_audio = sd.rec(n_samples, samplerate=FS, channels=CHANNELS, dtype="float32")
    sd.wait()
    
    # Extracting primary channel as mono and applying bandpass filter
    mono_audio = raw_audio[:, 0]
    filt_audio = sosfilt(sos, mono_audio)
    
    # Discarding first 100 ms of filter startup transient
    steady_audio = filt_audio[int(0.1 * FS):]
    
    # Slicing into 5 ms blocks and compute mean block energy
    num_blocks = len(steady_audio) // N_BLOCK
    blocks = steady_audio[:num_blocks * N_BLOCK].reshape(num_blocks, N_BLOCK)
    block_energies = np.sum(blocks ** 2, axis=1)
    
    mean_ambient_energy = float(np.mean(block_energies)) + 1e-12
    threshold = ENERGY_MULTIPLIER * mean_ambient_energy
    
    print(f"[CALIBRATED]  Mean 5ms Ambient Energy : {mean_ambient_energy:.4e}")
    print(f"              Fixed Trigger Threshold : {threshold:.4e} ({ENERGY_MULTIPLIER}x baseline)")
    return threshold, mean_ambient_energy

# Data acquision block
def record_class_dataset(class_name, target_count=40, base_dir="dataset"):
    # Captures 100 ms normalized impact transients using Short-Time Energy (STE).
    save_dir = os.path.join(base_dir, class_name)
    os.makedirs(save_dir, exist_ok=True)
    
    sos, zi = design_bandpass_filter()
    threshold, ambient_energy = calibrate_energy_threshold(sos, duration_sec=1.5)
    
    audio_queue = queue.Queue()

    def audio_callback(indata, frames, time_info, status):
        if status:
            print(f"Stream status: {status}", flush=True)
        audio_queue.put(indata[:, 0].copy())

    state = STATE_LISTENING
    pre_buffer = deque(maxlen=PRE_BLOCKS)
    capture_buffer = []
    cooldown_counter = 0
    captured_count = 0

    print("\n" + "=" * 60)
    print(f" RECORDING CLASS: '{class_name.upper()}' (Target: {target_count} taps)")
    print("=" * 60)
    print(" -> Tap the object on the table. Press Ctrl+C to stop early.\n")

    with sd.InputStream(
        samplerate=FS,
        blocksize=N_BLOCK,
        channels=CHANNELS,
        dtype="float32",
        callback=audio_callback
    ):
        try:
            while captured_count < target_count:
                raw_block = audio_queue.get()
                
                # Continuous stateful Butterworth bandpass filtering
                filt_block, zi = sosfilt(sos, raw_block, zi=zi)
                
                # Short-Time Energy (STE) over the 5 ms window
                block_energy = float(np.sum(filt_block ** 2))

                if state == STATE_LISTENING:
                    if block_energy > threshold and len(pre_buffer) == PRE_BLOCKS:
                        # Energy spike detected -> start capturing transient
                        state = STATE_CAPTURING
                        capture_buffer = list(pre_buffer) + [filt_block]
                        energy_ratio = block_energy / ambient_energy
                    else:
                        # Keeping rolling 10 ms pre-trigger memory
                        pre_buffer.append(filt_block)

                elif state == STATE_CAPTURING:
                    capture_buffer.append(filt_block)
                    if len(capture_buffer) >= TOTAL_BLOCKS:
                        # Assembling the 20 blocks into a 100 ms (4800-sample) signal
                        transient = np.concatenate(capture_buffer)
                        
                        # Peak-normalization
                        peak_amp = float(np.max(np.abs(transient))) + 1e-12
                        norm_transient = (transient / peak_amp).astype(np.float32)
                        
                        captured_count += 1
                        file_stem = f"{class_name}_{captured_count:03d}"
                        npy_path = os.path.join(save_dir, f"{file_stem}.npy")
                        wav_path = os.path.join(save_dir, f"{file_stem}.wav")
                        
                        # Saving .npy for processing and .wav for listening
                        np.save(npy_path, norm_transient)
                        wavfile.write(
                            wav_path,
                            FS,
                            (norm_transient * 32767).astype(np.int16))
                        print(
                            f" [Tap {captured_count:02d}/{target_count:02d}] "
                            f"Saved {file_stem}.npy | "
                            f"Energy: {energy_ratio:6.1f}x baseline | "
                            f"Peak: {peak_amp:.4f}")
                        
                        # 300 ms cooldown
                        state = STATE_COOLDOWN
                        cooldown_counter = COOLDOWN_BLOCKS
                        capture_buffer = []

                elif state == STATE_COOLDOWN:
                    pre_buffer.append(filt_block)
                    cooldown_counter -= 1
                    if cooldown_counter <= 0:
                        state = STATE_LISTENING

        except KeyboardInterrupt:
            print("\n[STOPPED] Recording interrupted by user.")

    print(f"\n[DONE] Saved {captured_count} samples to '{save_dir}/'.\n")

# CLI LAUNCHER
if __name__ == "__main__":
    CLASSES = [
        "hand_palm",
        "notebook",
        "plastic_pen",
        "metal_keys",
        "metal_coin"]
    
    print("=" * 60)
    print("  SHORT-TIME ENERGY (STE) ACOUSTIC TRANSIENT RECORDER")
    print("=" * 60)
    for idx, cls in enumerate(CLASSES):
        print(f"  [{idx}] {cls}")
    
    choice = int(input("\nSelect class index to record (0-4): ").strip())
    selected_class = CLASSES[choice]
        
    num_taps = input("Number of taps to record [default 40]: ").strip()
    target_taps = int(num_taps) if num_taps.isdigit() else 40
    
    record_class_dataset(selected_class, target_count=target_taps)