import os
import time
import psutil
import re
import unicodedata
import requests
from jiwer import wer
import csv

# --- Normalización de texto ---
def normalize(text):
    text = text.lower()
    text = ''.join(c for c in unicodedata.normalize('NFD', text) if unicodedata.category(c) != 'Mn')  # sin tildes
    text = re.sub(r"[^\w\s]", "", text)  # sin signos
    text = re.sub(r"\s+", " ", text).strip()
    return text

# --- Transcripción con Kaldi-Rhasspy ---
def transcribe_audio(audio_path, rhasspy_url="http://localhost:12101/api/speech-to-text"):
    with open(audio_path, "rb") as f:
        response = requests.post(
            rhasspy_url,
            headers={"Content-Type": "audio/wav"},
            data=f
        )
    if response.status_code == 200:
        data = response.json()
        return data.get("text", "")
    else:
        raise RuntimeError(f"Error {response.status_code}: {response.text}")

# --- Configuración ---
AUDIO_DIR = "test"
TRANSCRIPT_FILE = os.path.join(AUDIO_DIR, "transc.txt")

REFERENCE_TEXTS = {}
if not os.path.exists(TRANSCRIPT_FILE):
    raise FileNotFoundError(f"No se encontró '{TRANSCRIPT_FILE}' en {AUDIO_DIR}.")
with open(TRANSCRIPT_FILE, "r", encoding="utf-8") as f:
    for line in f:
        parts = line.strip().split("\t", 1)
        if len(parts) == 2:
            audio_name, transcript = parts
            if audio_name.lower().endswith(".opus"):
                audio_name = audio_name[:-5] + ".wav"
            else:
                audio_name = f"{audio_name}.wav" if not audio_name.lower().endswith(".wav") else audio_name
            REFERENCE_TEXTS[audio_name] = transcript

# --- Evaluación ---
def evaluate_stt(audio_path, reference_text):
    process = psutil.Process(os.getpid())
    mem_start = process.memory_info().rss / (1024 * 1024)

    cpu_start = psutil.cpu_percent(interval=None)

    start_time = time.time()
    transcription = transcribe_audio(audio_path)
    latency = time.time() - start_time

    error_rate = wer(normalize(reference_text), normalize(transcription)) * 100

    cpu_usage = psutil.cpu_percent(interval=None)
    mem_end = process.memory_info().rss / (1024 * 1024)
    mem_usage = max(0, mem_end - mem_start)

    return {
        "Transcripción": transcription,
        "WER (%)": round(error_rate, 2),
        "Latencia (s)": round(latency, 2),
        "CPU (%)": round(cpu_usage, 1),
        "RAM (MB)": round(mem_usage, 1)
    }

# --- Ejecutar ---
results = {}
for audio_file, text in REFERENCE_TEXTS.items():
    audio_path = os.path.join(AUDIO_DIR, audio_file)
    if os.path.exists(audio_path):
        try:
            results[audio_file] = evaluate_stt(audio_path, text)
        except Exception as e:
            results[audio_file] = {"Transcripción": f"ERROR: {e}", "WER (%)": None, "Latencia (s)": None, "CPU (%)": None, "RAM (MB)": None}

# --- Mostrar ---
print("\nResultados de Evaluación - Kaldi Rhasspy STT")
print("=" * 50)
print(f"{'Audio':<30} | {'WER (%)':<8} | {'Latencia (s)':<12} | {'CPU (%)':<8} | {'RAM (MB)':<8} | Transcripción")
print("-" * 110)
for audio, data in results.items():
    print(
        f"{audio:<30} | {str(data['WER (%)']):<8} | {str(data['Latencia (s)']):<12} | "
        f"{str(data['CPU (%)']):<8} | {str(data['RAM (MB)']):<8} | {data['Transcripción']}"
    )

# --- Guardar CSV ---
with open("resultados_kaldi_rhasspy.csv", "w", newline="", encoding="utf-8") as csvfile:
    writer = csv.DictWriter(csvfile, fieldnames=["Audio", "WER (%)", "Latencia (s)", "CPU (%)", "RAM (MB)", "Transcripción"])
    writer.writeheader()
    for audio, data in results.items():
        row = {"Audio": audio, **data}
        writer.writerow(row)

print("\nResultados guardados en 'resultados_kaldi_rhasspy.csv'")
