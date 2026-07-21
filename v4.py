import os
import subprocess

# --- CONFIGURATION ---
HF_TOKEN = "<paste here>" 
MODEL_SIZE = "large-v3-turbo"

# Define paths pointing to your Google Drive
DRIVE_BASE_PATH = "/content/drive/My Drive/Colab Notebooks/"
AUDIO_FILE_NAME = "temp_audio.wav"  # Make sure this matches your file name in Drive exactly

INPUT_AUDIO_PATH = os.path.join(DRIVE_BASE_PATH, AUDIO_FILE_NAME)
OUTPUT_DIR = DRIVE_BASE_PATH

if not os.path.exists(INPUT_AUDIO_PATH):
    print(f"[!] Error: Could not find '{AUDIO_FILE_NAME}' in the root of your Google Drive.")
    print("Please check the file name or folder location.")
else:
    print("[*] Found audio file in Google Drive. Launching GPU processing...")
    
    cmd = [
        "whisperx",
        INPUT_AUDIO_PATH,
        "--model", MODEL_SIZE,
        "--device", "cuda",
        "--compute_type", "float16",
        "--language", "en",
        "--hf_token", HF_TOKEN,
        "--diarize",
        "--highlight_words", "False",
        "--output_dir", OUTPUT_DIR
    ]

    try:
        subprocess.run(cmd, check=True)
        print(f"\n[+] Success! Your transcripts have been saved directly to your Google Drive root folder.")
    except subprocess.CalledProcessError as e:
        print(f"\n[!] Execution failed with exit code: {e.returncode}")