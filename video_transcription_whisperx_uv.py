#!/usr/bin/env uv run
# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = [
#     "torch==2.8.0",
#     "torchaudio==2.8.0",
#     "whisperx @ git+https://github.com/m-bain/whisperX.git",
# ]
# [tool.uv]
# index-url = "https://download.pytorch.org/whl/cpu"
# extra-index-url = ["https://pypi.org/simple"]
# ///

import os
import sys
import subprocess

# --- CONFIGURATION ---
HF_TOKEN = "<paste here>" 
MODEL_SIZE = "large-v3-turbo"  # Or "large-v3" for max accuracy

def main():
    if HF_TOKEN == "paste_your_hf_token_here":
        print("[!] Please edit the script and paste your Hugging Face Token into the HF_TOKEN variable.")
        sys.exit(1)

    if len(sys.argv) < 2:
        print("Usage: uv run transcribe.py <path_to_video_file>")
        sys.exit(1)

    video_path = sys.argv[1]
    if not os.path.exists(video_path):
        print(f"[!] Error: File '{video_path}' not found.")
        sys.exit(1)

    # 1. Ensure system ffmpeg is present
    if subprocess.run(["which", "ffmpeg"], capture_output=True).returncode != 0:
        print("[*] ffmpeg not found. Installing via dnf...")
        subprocess.run(["sudo", "dnf", "install", "-y", "ffmpeg"], check=True)

    print(f"[*] Beginning 3-pass CPU transcription framework for: {video_path}")
    print("[*] Setting engine to CPU with INT8 quantization...")

    # 2. Invoke WhisperX directly via Python's subsystem
    # This ensures it uses the precise isolated environment uv spun up.
    cmd = [
        "whisperx",
        video_path,
        "--model", MODEL_SIZE,
        "--device", "cpu",
        "--compute_type", "int8",        # Compresses math to run efficiently on pure CPU
        "--language", "en",              # Keeps transcription targeted to English accents
        "--hf_token", HF_TOKEN,          # Validates token for diarization access
        "--diarize",                     # Spills speaker labels 
        "--highlight_words", "False"
    ]

    try:
        subprocess.run(cmd, check=True)
        print("\n[+] Done! Output transcripts (.txt, .srt, .json) are ready in your folder.")
    except subprocess.CalledProcessError as e:
        print(f"\n[!] Job stopped with exit code: {e.returncode}")

if __name__ == "__main__":
    main()