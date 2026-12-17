# FlyGlass — Configuración de Modelos (Google AI Studio y Ollama)

FlyGlass está pensado para operar inicialmente con **Google AI Studio (`google/gemini-2.5-flash`)** por su velocidad, soporte multimodal y *tool calling* confiable, y permitirte migrar o comparar en cualquier momento contra **modelos open source locales o en red ejecutados con Ollama**.

---

## 1. Google AI Studio (Modelo por defecto)

El modelo por defecto de FlyGlass es `google/gemini-2.5-flash`, conectado al endpoint compatible con OpenAI de Google AI Studio (`https://generativelanguage.googleapis.com/v1beta/openai/`).

> **Nota:** En cuentas nuevas de Google AI Studio, si `google/gemini-2.5-flash` devuelve `HTTP 404`, usa `google/gemini-3.5-flash-lite` (verificado en vivo con `scripts/eval_models.py`).

### Configurar la API Key

Obtén tu clave en [aistudio.google.com/apikey](https://aistudio.google.com/apikey) y configúrala de cualquiera de estas dos formas:

1. **Desde la interfaz de FlyGlass:** en la ventana de bienvenida (*Permissions and key…*) o en **Settings → Models**, pega la clave; se guardará de forma segura en el llavero del sistema operativo (macOS Keychain, Windows Credential Manager o Linux Secret Service).
2. **Por variable de entorno:** FlyGlass acepta tanto `GEMINI_API_KEY` (preferida) como `GOOGLE_API_KEY` (fallback):

```bash
# macOS / Linux
export GEMINI_API_KEY="tu_api_key"

# Windows (PowerShell)
$env:GEMINI_API_KEY = "tu_api_key"
```

### Verificar la conexión

```bash
# Diagnóstico completo + ping real al modelo
cargo run --manifest-path src-tauri/Cargo.toml --quiet -- --doctor --ping

# Evaluación de conectividad y tool calling en seco (sin tocar el escritorio)
python3 scripts/eval_models.py --models google/gemini-2.5-flash
```

---

## 2. Conexión con Ollama (Modelos Open Source)

FlyGlass soporta **Ollama** sin necesidad de API Key en Windows, macOS y Linux.

### Ollama local (por defecto)

1. Instala e inicia Ollama (`ollama serve`).
2. Descarga un modelo compatible con *tool calling* (y visión si deseas operar con capturas de pantalla):
   ```bash
   ollama pull qwen2.5vl:7b
   ```
3. En **Settings → Models**, selecciona el preset **Ollama (local)** o escribe `ollama/<nombre-del-modelo>` (por ejemplo `ollama/qwen2.5vl:7b`) y haz clic en **Save**.

### Ollama remoto (otro equipo o servidor con GPU)

Si ejecutas Ollama en otra máquina de tu red local, define `OLLAMA_HOST` o `OPENSKYDIVE_OLLAMA_BASE` antes de iniciar FlyGlass:

```bash
# macOS / Linux
export OLLAMA_HOST="http://192.168.1.50:11434"

# Windows (PowerShell)
$env:OLLAMA_HOST = "http://192.168.1.50:11434"
```

FlyGlass normaliza automáticamente el prefijo `http://` y el sufijo `/v1`.

### Listar modelos instalados en Ollama

```bash
python3 scripts/eval_models.py --list-ollama
```

---

## 3. Comparar Google AI Studio vs. Ollama

El script [`scripts/eval_models.py`](../scripts/eval_models.py) evalúa uno o varios modelos en modo seguro (sin hacer clics reales) midiendo latencia de `ping` y validez de llamadas a la herramienta `computer_use`:

```bash
python3 scripts/eval_models.py --models google/gemini-2.5-flash ollama/qwen2.5vl:7b
```

Para guardar resultados estructurados en JSON:

```bash
python3 scripts/eval_models.py --models google/gemini-2.5-flash ollama/qwen2.5vl:7b --json
```

> **Nota para pruebas futuras con modelos pequeños:** El motor `openJiuwen` envía árboles de accesibilidad extensos. Si un modelo en Ollama trunca instrucciones con su contexto por defecto (2048–4096 tokens), se recomienda crear un `Modelfile` con `PARAMETER num_ctx 16384` o superior, o combinarlo más adelante con el modelo local de ubicación visual (`GUI-Actor-2B`, ver [`docs/local-model.md`](local-model.md)).
