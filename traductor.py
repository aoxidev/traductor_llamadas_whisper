from faster_whisper import WhisperModel
import soundfile as sf
import time

audio, sr = sf.read("tecnico.wav", dtype="float32")

VOCAB = "GitLab, Docker, Kubernetes, OpenResty, Vultr, pipeline, runner, deploy, stage, red.dev"

model = WhisperModel("small", device="cpu", compute_type="int8", cpu_threads=8)

for prompt in [None, VOCAB]:
    inicio = time.time()
    segments, info = model.transcribe(
        audio, task="translate", language="es",
        vad_filter=False, initial_prompt=prompt,
    )
    texto = " ".join(s.text for s in segments)
    etiqueta = "CON vocabulario" if prompt else "SIN vocabulario"
    print(f"--- {etiqueta} ({time.time()-inicio:.1f} s) ---")
    print(texto.strip() + "\n")
