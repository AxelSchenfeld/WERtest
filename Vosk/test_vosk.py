import os
import json
import time
import wave
import psutil
import re
import unicodedata
from jiwer import wer
from vosk import Model as VoskModel, KaldiRecognizer
import csv

# --- Normalización de texto ---
def normalize(text):
    text = text.lower()
    text = ''.join(c for c in unicodedata.normalize('NFD', text) if unicodedata.category(c) != 'Mn')  # sin tildes
    text = re.sub(r"[^\w\s]", "", text)  # sin signos
    text = re.sub(r"\s+", " ", text).strip()
    return text

# --- Transcripción con Vosk ---
def transcribe_audio(audio_path, model):
    wf = wave.open(audio_path, "rb")

    if wf.getnchannels() != 1 or wf.getsampwidth() != 2 or wf.getframerate() not in [8000, 16000, 44100]:
        raise ValueError("El audio debe ser WAV mono PCM con 8kHz, 16kHz o 44.1kHz")

    rec = KaldiRecognizer(model, wf.getframerate())
    rec.SetWords(True)

    results = []
    while True:
        data = wf.readframes(4000)
        if len(data) == 0:
            break
        if rec.AcceptWaveform(data):
            part_result = json.loads(rec.Result())
            results.append(part_result.get("text", ""))

    final_result = json.loads(rec.FinalResult())
    results.append(final_result.get("text", ""))

    return " ".join(results).strip()

# --- Configuración ---
AUDIO_DIR = "test"   # <-- donde están tus .wav
TRANSCRIPT_FILE = os.path.join(AUDIO_DIR, "transc.txt")

REFERENCE_TEXTS = {}
if not os.path.exists(TRANSCRIPT_FILE):
    raise FileNotFoundError(f"No se encontró '{TRANSCRIPT_FILE}'. Asegurate que esté en la carpeta '{AUDIO_DIR}'.")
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

# --- Inicializar modelo ---
model_path = r"/home/axel/Documentos/Program/proyecto_voz/TP-FINAL-IA/Vosk/Modelo/vosk-model-small-es-0.42"
if not os.path.exists(model_path):
    raise FileNotFoundError(f"Modelo Vosk no encontrado en {model_path}.")

model = VoskModel(model_path)

# --- Función de evaluación ---
def evaluate_stt(audio_path, reference_text):
    process = psutil.Process(os.getpid())
    mem_start = process.memory_info().rss / (1024 * 1024)  # MB

    cpu_start = psutil.cpu_percent(interval=None)  # uso global de CPU (todos los núcleos)

    start_time = time.time()
    transcription = transcribe_audio(audio_path, model)
    latency = time.time() - start_time

    error_rate = wer(normalize(reference_text), normalize(transcription)) * 100

    cpu_usage = psutil.cpu_percent(interval=None)  # ya en todos los cores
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
print("\nResultados de Evaluación - Vosk STT")
print("=" * 50)
print(f"{'Audio':<30} | {'WER (%)':<8} | {'Latencia (s)':<12} | {'CPU (%)':<8} | {'RAM (MB)':<8} | Transcripción")
print("-" * 110)
for audio, data in results.items():
    print(
        f"{audio:<30} | {str(data['WER (%)']):<8} | {str(data['Latencia (s)']):<12} | "
        f"{str(data['CPU (%)']):<8} | {str(data['RAM (MB)']):<8} | {data['Transcripción']}"
    )

# --- Guardar CSV ---
with open("resultados_vosk.csv", "w", newline="", encoding="utf-8") as csvfile:
    writer = csv.DictWriter(csvfile, fieldnames=["Audio", "WER (%)", "Latencia (s)", "CPU (%)", "RAM (MB)", "Transcripción"])
    writer.writeheader()
    for audio, data in results.items():
        row = {"Audio": audio, **data}
        writer.writerow(row)

print("\nResultados guardados en 'resultados_vosk.csv'")
