import subprocess

# --- CONFIGURATION ---
HF_TOKEN = "<paste here>" 
AUDIO_PATH = "temp_audio.wav"
MODEL_SIZE = "large-v3-turbo"

print("[*] Launching WhisperX cloud processing...")

cmd = [
    "whisperx",
    AUDIO_PATH,
    "--model", MODEL_SIZE,
    "--device", "cuda",             # Instructs WhisperX to leverage the free cloud GPU
    "--compute_type", "float16",    # Optimal math matrix processing for NVIDIA T4 chips
    "--language", "en",
    "--hf_token", HF_TOKEN,
    "--diarize",
    "--highlight_words", "False"
]

subprocess.run(cmd, check=True)
print("\n[+] Success! Transcription pipeline finalized.")