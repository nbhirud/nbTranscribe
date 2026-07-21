#!/usr/bin/env uv run
# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = [
#     "torch==2.8.0",
#     "torchaudio==2.8.0",
#     "whisperx @ git+https://github.com/m-bain/whisperX.git",
# ]
# [tool.uv]
# index-url = "https://pypi.org/simple"
# [[tool.uv.index]]
# name = "pytorch-cpu"
# url = "https://download.pytorch.org/whl/cpu"
# explicit = true
# [tool.uv.sources]
# torch = { index = "pytorch-cpu" }
# torchaudio = { index = "pytorch-cpu" }
# ///

import os
import sys
import subprocess

HF_TOKEN = "<paste here>" 
MODEL_SIZE = "large-v3-turbo"

def main():
    if HF_TOKEN == "paste_your_hf_token_here":
        print("[!] Please edit the script and paste your Hugging Face Token.")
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
        print("[*] ffmpeg missing. Installing...")
        subprocess.run(["sudo", "dnf", "install", "-y", "ffmpeg"], check=True)

    # 2. Convert to clean temporary WAV file to avoid runtime media container parsing issues
    audio_extracted = "temp_extracted_audio.wav"
    print("[*] Pre-extracting audio stream to native 16kHz WAV format...")
    extract_cmd = ["ffmpeg", "-y", "-i", video_path, "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1", audio_extracted]
    subprocess.run(extract_cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    print("[*] Processing transcription with WhisperX framework...")
    
    # 3. Fire WhisperX directly on the clean audio file
    cmd = [
        "whisperx",
        audio_extracted,
        "--model", MODEL_SIZE,
        "--device", "cpu",
        "--compute_type", "int8",        # Native math compression for CPU scaling
        "--language", "en",
        "--hf_token", HF_TOKEN,
        "--diarize",
        "--highlight_words", "False"
    ]

    try:
        subprocess.run(cmd, check=True)
        print("\n[+] Done! Output transcripts are ready in your folder.")
        
        if os.path.exists(audio_extracted):
            os.remove(audio_extracted)
            
    except subprocess.CalledProcessError as e:
        print(f"\n[!] Job stopped with exit code: {e.returncode}")

if __name__ == "__main__":
    main()





# uvx --with "torch" --with "torchaudio" --index-url https://download.pytorch.org/whl/cpu whisperx temp_audio.wav \
#   --model large-v3-turbo \
#   --device cpu \
#   --compute_type int8 \
#   --language en \
#   --hf_token "<paste here>" \
#   --diarize \
#   --highlight_words False

# uvx --from git+https://github.com/m-bain/whisperX.git whisperx temp_audio.wav \
#   --model large-v3-turbo \
#   --device cpu \
#   --compute_type int8 \
#   --language en \
#   --hf_token "<paste here>" \
#   --diarize \
#   --highlight_words False