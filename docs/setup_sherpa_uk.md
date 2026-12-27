# Швидкий запуск (Ukrainian fine-tune + Silero VAD + On-Demand RAM)

Ця інструкція дозволяє відтворити на Windows локальну конфігурацію з:
- українським fine-tune **Parakeet TDT 0.6B** (`Maximilian228/Geode-STT-parakeet-uk`, `uk + en`) через `sherpa-onnx`
- **Silero VAD** із кільцевим pre-roll буфером (не обрізає перші слова)
- **режимом економії RAM** (`LOCAL_ON_DEMAND=1`): у простої ~100 МБ, під час диктування ~1.05 ГБ, вивантаження через 60 с після зупинки, тихий прогрів кешу Windows через 3 хв після старту (без зносу SSD)
- автоприглушенням звуку (`DUCK_DIVISOR=2`)

> **Важливо:** зараз `dictate.py` автоматично завантажує базову модель (`onnx-asr`), а для `sherpa` + `geode-parakeet-uk` + `silero_vad.onnx` файли потрібно один раз скачати у папку `models\` за кроками нижче.

## 1. Клонувати репозиторій і встановити залежності

У PowerShell:

```powershell
git clone -b feat/multimonitor-badge-and-sherpa https://github.com/Nyaxim/offline-voice-typing.git
cd offline-voice-typing
python -m venv venv
.\venv\Scripts\pip install -r requirements.txt
.\venv\Scripts\pip install sherpa-onnx huggingface_hub
```

## 2. Завантажити модель розпізнавання (`geode-parakeet-uk`)

```powershell
.\venv\Scripts\python -c "from huggingface_hub import snapshot_download; snapshot_download('Maximilian228/Geode-STT-parakeet-uk', local_dir=r'models\geode-parakeet-uk')"
```

У результаті в `models\geode-parakeet-uk\` мають з’явитися:
- `encoder.int8.onnx`
- `decoder.int8.onnx`
- `joiner.int8.onnx`
- `tokens.txt`

## 3. Завантажити Silero VAD

```powershell
Invoke-WebRequest -Uri "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx" -OutFile "models\silero_vad.onnx"
```

## 4. Перевірити `settings.txt`

У репозиторії вже виставлені рекомендовані значення:
- `ENGINE=local`
- `LOCAL_BACKEND=sherpa`
- `LOCAL_MODEL=models\geode-parakeet-uk`
- `LOCAL_ON_DEMAND=1`
- `LOCAL_UNLOAD_DELAY=60`
- `LOCAL_PRECACHE_DELAY=180`
- `VAD_MODE=silero`
- `VAD_THRESHOLD=0.35`
- `VAD_MIN_SPEECH=0.12`
- `MIN_PHRASE=0.35`
- `DUCK_DIVISOR=2`
- `DOUBLE_TAP=ctrl`

## 5. Запуск

- Для тесту з консоллю: `start_console.cmd`
- Для фонового режиму (без консолі):
  ```powershell
  .\venv\Scripts\pythonw.exe dictate.py
  ```
- Для автозапуску з Windows: створіть ярлик у `%APPDATA%\Microsoft\Windows\Start Menu\Programs\Startup` на `venv\Scripts\pythonw.exe` з аргументом `"<шлях>\dictate.py"` і робочою папкою `<шлях>`.

Керування: **подвійне натискання Ctrl** вмикає/вимикає диктування.

## Коротко про режими пам’яті

| Параметр | Значення | Ефект |
|---|---|---|
| `LOCAL_ON_DEMAND` | `1` / `0` | `1` — тримати ~100 МБ у простої, вантажити лише під час диктування |
| `LOCAL_UNLOAD_DELAY` | `60` | Через скільки секунд після вимкнення звільнити RAM (~1 ГБ) |
| `LOCAL_PRECACHE_DELAY` | `180` | Через скільки секунд після старту тихо прочитати файли моделі в кеш Windows (`0` = вимкнути) |
