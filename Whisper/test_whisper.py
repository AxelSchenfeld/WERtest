import os
import json
import time
import psutil
import re
import unicodedata
from jiwer import wer
import whisper
import csv

# --- Normalización de texto ---
def normalize(text):
    text = text.lower()
    text = ''.join(c for c in unicodedata.normalize('NFD', text) if unicodedata.category(c) != 'Mn')  # sin tildes
    text = re.sub(r"[^\w\s]", "", text)  # sin signos
    text = re.sub(r"\s+", " ", text).strip()
    return text

# --- Configuración ---
AUDIO_DIR = "test"   # <-- donde están tus .wav
TRANSCRIPT_FILE = os.path.join(AUDIO_DIR, "transc.txt")

# Construir REFERENCE_TEXTS desde transc.txt
REFERENCE_TEXTS = {}
if not os.path.exists(TRANSCRIPT_FILE):
    raise FileNotFoundError(f"No se encontró '{TRANSCRIPT_FILE}'. Asegurate que esté en la carpeta '{AUDIO_DIR}'.")
with open(TRANSCRIPT_FILE, "r", encoding="utf-8") as f:
    for line in f:
        parts = line.strip().split("\t", 1)
        if len(parts) == 2:
            audio_name, transcript = parts
            if not audio_name.lower().endswith(".wav"):
                audio_name = f"{audio_name}.wav"
            REFERENCE_TEXTS[audio_name] = transcript

# --- Inicializar modelo Whisper ---
# Puedes usar: "tiny", "base", "small", "medium", "large"
model_name = "small"
model = whisper.load_model(model_name)

# --- Función de evaluación ---
def evaluate_stt(audio_path, reference_text):
    process = psutil.Process(os.getpid())
    cpu_start = process.cpu_percent(interval=None)
    mem_start = process.memory_info().rss / (1024 * 1024)  # MB

    start_time = time.time()
    result = model.transcribe(audio_path, language="es", fp16=False)  # forzar FP32 en CPU
    latency = time.time() - start_time

    transcription = result.get("text", "").strip()

    # Calcular WER con normalización
    error_rate = wer(normalize(reference_text), normalize(transcription)) * 100
    cpu_usage = process.cpu_percent(interval=None) - cpu_start

    mem_end = process.memory_info().rss / (1024 * 1024)
    mem_usage = max(0, mem_end - mem_start)  # nunca negativo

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
print("\nResultados de Evaluación - Whisper STT")
print("=" * 50)
print(f"{'Audio':<30} | {'WER (%)':<8} | {'Latencia (s)':<12} | {'CPU (%)':<8} | {'RAM (MB)':<8} | Transcripción")
print("-" * 110)
for audio, data in results.items():
    print(
        f"{audio:<30} | {str(data['WER (%)']):<8} | {str(data['Latencia (s)']):<12} | "
        f"{str(data['CPU (%)']):<8} | {str(data['RAM (MB)']):<8} | {data['Transcripción']}"
    )

# --- Guardar CSV ---
with open("resultados_whisper.csv", "w", newline="", encoding="utf-8") as csvfile:
    writer = csv.DictWriter(csvfile, fieldnames=["Audio", "WER (%)", "Latencia (s)", "CPU (%)", "RAM (MB)", "Transcripción"])
    writer.writeheader()
    for audio, data in results.items():
        row = {"Audio": audio, **data}
        writer.writerow(row)

print("\nResultados guardados en 'resultados_whisper.csv'")
