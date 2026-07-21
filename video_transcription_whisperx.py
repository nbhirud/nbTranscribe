#!/usr/bin/env python3
import os
import subprocess
import sys

# #####################################

# #!/bin/bash

# set -eux

# curl -LsSf https://astral.sh/uv/install.sh | sh

# uvx whisperx

# huggingface token - <paste here>

# uvx whisperx "path/to/video.mp4" \
#     --model large-v3 \
#     --compute_type int8 \
#     --language en \
#     --diarize \
#     --hf_token <paste here> \
#     --output_format all

# #####################################


# --- CONFIGURATION ---
# Replace with your Hugging Face Token
HF_TOKEN = "<paste here>" 

# Choose your model size: "large-v3-turbo" (Fast/Accurate) or "large-v3" (Maximum Accuracy)
MODEL_SIZE = "large-v3-turbo" 

def setup_environment():
    """Sets up a virtual environment and installs system/python requirements."""
    print("[*] Checking system dependencies...")
    # Ensure ffmpeg is installed (Required by WhisperX)
    if subprocess.run(["which", "ffmpeg"], capture_output=True).returncode != 0:
        print("[!] ffmpeg not found. Installing via dnf...")
        subprocess.run(["sudo", "dnf", "install", "-y", "ffmpeg"], check=True)

    if not os.path.exists("venv_whisperx"):
        print("[*] Creating Python Virtual Environment...")
        subprocess.run([sys.executable, "-m", "venv", "venv_whisperx"], check=True)
        
    print("[*] Installing/Updating WhisperX and torch inside venv...")
    # Ensure we explicitly pull the CPU version of PyTorch to minimize overhead
    pip_path = os.path.join("venv_whisperx", "bin", "pip")
    subprocess.run([pip_path, "install", "torch", "torchvision", "torchaudio", "--index-url", "https://download.pytorch.org/whl/cpu"], check=True)
    subprocess.run([pip_path, "install", "whisperx"], check=True)

def run_transcription(video_path):
    """Executes WhisperX transcription via CPU optimizations."""
    venv_whisperx_bin = os.path.abspath("venv_whisperx/bin/whisperx")
    
    if not os.path.exists(video_path):
        print(f"[!] Error: Input file '{video_path}' not found.")
        sys.exit(1)

    print(f"[*] Starting transcription pipeline for: {video_path}")
    print("[*] Using CPU with INT8 Quantization. This will take a while but will run smoothly...")

    # Build the optimization command for CPU execution
    cmd = [
        venv_whisperx_bin,
        video_path,
        "--model", MODEL_SIZE,
        "--device", "cpu",
        "--compute_type", "int8",        # Critical for memory and speed efficiency on CPU
        "--language", "en",              # Lock down English to optimize alignment passes
        "--hf_token", HF_TOKEN,          # Passes validation token for speaker tracking
        "--diarize",                     # Triggers the speaker identification pass
        "--highlight_words", "False"
    ]

    try:
        subprocess.run(cmd, check=True)
        print("\n[+] Success! Transcription completed.")
        print("[+] Check your directory for generated files (.txt, .srt, .json) matching your video name.")
    except subprocess.CalledProcessError as e:
        print(f"\n[!] Transcription failed with exit code: {e.returncode}")

if __name__ == "__main__":
    if HF_TOKEN == "paste_your_hf_token_here":
        print("[!] Please open this script and paste your Hugging Face Token into the HF_TOKEN variable.")
        sys.exit(1)

    if len(sys.argv) < 2:
        print("Usage: python3 transcribe.py <path_to_video_file>")
        sys.exit(1)

    input_video = sys.argv[1]
    
    setup_environment()
    run_transcription(input_video)