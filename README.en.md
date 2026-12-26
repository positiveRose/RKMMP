# RKMMP — speech dialogue transcription and analysis

[Русский](README.md) · [Architecture](docs/architecture.md) · [Evaluation](docs/evaluation.md) · [Synthetic example](examples/README.md)

An individual RKMMP project for the 09.02.07 program, titled “Development of an intelligent system for recognizing and analyzing speech dialogues using artificial intelligence and RAG.”

The project turns audio or video into a Russian-language transcript with timestamps and speaker IDs. A separate application searches documents and can generate answers with source citations.

## Features and stack

- The Streamlit and CLI entry points share a Python pipeline. FFmpeg extracts the first audio stream to mono 16 kHz PCM. Community-1 (pyannote.audio) detects speaker turns. Faster-whisper uses Whisper Small by default. D0 Alignment maps recognized words to speaker turns.
- The interface supports corrections to text and speaker labels and exports revised versions as DOCX, TXT and Dialogue JSON. Speaker IDs are scoped to a recording.
- Search accepts TXT, DOCX and Dialogue JSON. SQLite stores versioned documents. Filters cover document, version, meeting, speaker and time. BM25 runs locally without model weights. Dense search uses multilingual E5 embeddings, and Hybrid search combines lexical and dense rankings using RRF.
- Answer generation supports a local llama.cpp server and DeepSeek Flash. RAGAS is used in the separate research workflow.

```mermaid
flowchart LR
    A["Audio or video"] --> F["FFmpeg"]
    F --> D["Community-1"]
    F --> W["Whisper Small"]
    D --> L["D0 Alignment"]
    W --> L
    L --> J["DOCX · TXT · Dialogue JSON"]
    J --> S["Versioned documents · SQLite"]
    S --> R["BM25 · Dense · Hybrid"]
    Q["Question and filters"] --> R
    R --> P["Passages and citations"]
    P --> G["Answer when generation is enabled"]
```

## Repository layout

| Path | Purpose |
| --- | --- |
| [app.py](app.py), [cli.py](cli.py) | Audio and video processing |
| [rag_app.py](rag_app.py) | Indexing, retrieval and document-based answers |
| [src/](src/) | Pipeline, data models, exports and RAG modules |
| [rag_study/](rag_study/) | Experiments, diagnostics and RAGAS adapter |
| [tests/](tests/), [.github/workflows/test.yml](.github/workflows/test.yml) | Local regression suite and CI |
| [examples/](examples/), [docs/](docs/) | Synthetic fixtures and technical documentation |

## Installation

Use 64-bit Python 3.12. The commands below use PowerShell on Windows. The core dependencies are sufficient for BM25. Audio processing also needs FFmpeg, storage for model weights and temporary PCM, PyTorch and CTranslate2. The `imageio-ffmpeg` binary is used if a system FFmpeg is unavailable. GPU use requires compatible hardware, drivers and libraries for both ML backends. See the [Windows setup](docs/windows.md) for the tested CUDA 13 profile and the separate CUDA 12 runtime used by CTranslate2. CPU is supported.

From the cloned repository root:

```powershell
py -3.12 -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install -r requirements-core.txt
Copy-Item .env.example .env
```

To enable audio processing, install the additional dependencies. This example uses CPU wheels. For GPU use, select a compatible [PyTorch index](https://pytorch.org/get-started/locally/) and use `python doctor.py` to inspect both ML backends.

```powershell
& $python -m pip install torch==2.13.0 torchaudio==2.11.0 torchcodec==0.17.0 --index-url https://download.pytorch.org/whl/cpu
& $python -m pip install -r requirements.txt
```

For Dense and Hybrid search, add E5 dependencies to the core environment. Skip the first command if the supported PyTorch version is already present.

```powershell
& $python -m pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cpu
& $python -m pip install -r requirements-e5.txt
& .\.venv\Scripts\hf.exe download intfloat/multilingual-e5-small --revision fd1525a9fd15316a2d503bf26ab031a61d056e98
```

Set `RKMMP_RAG_E5` to the returned snapshot directory. Its basename must match the revision hash and it must contain `model.safetensors`. On Linux/macOS, use `python3.12 -m venv .venv`, `.venv/bin/python` and `.venv/bin/hf` with PyTorch installation instructions for your platform. The Win32 memory profiler and some historical CUDA diagnostics target Windows.

## Models and environment

Before processing audio, accept the [Community-1](https://huggingface.co/pyannote/speaker-diarization-community-1) access terms and set a Hugging Face read token in your local `.env`. [Whisper Small](https://huggingface.co/Systran/faster-whisper-small) and Community-1 weights download on the first processing run if absent from the cache. The CLI accepts a local Whisper model directory in `--model`. The optional [multilingual E5](https://huggingface.co/intfloat/multilingual-e5-small) snapshot is downloaded with the command above. BM25 is available after the core installation.

[.env.example](.env.example) contains blank fields. Process environment values take precedence. Relative paths for application settings start at the repository root. Use absolute paths for third-party cache environment variables.

| Variables | Purpose |
| --- | --- |
| `RKMMP_STORAGE`, `RKMMP_INPUTS`, `RKMMP_OUTPUTS` | Storage, uploads and exports. Defaults are `data/`, `inputs/` and `outputs/` |
| `HF_TOKEN`, `HF_HOME`, `TORCH_HOME` | Model access and caches. Caches default to the `cache/` subdirectory of storage |
| `FFMPEG_PATH` | Path to an FFmpeg executable |
| `RKMMP_AUTH_MODE`, `RKMMP_AUTH_ROOT`, `RKMMP_OIDC_ISSUER` | Access mode, private absolute root and OIDC issuer. See the [access guide](docs/access.md) |
| `RKMMP_RAG_E5`, `RKMMP_RAG_E5_DEVICE`, `RKMMP_E5_PYTHON` | E5 snapshot, device (CPU by default) and separate interpreter for evaluation |
| `RKMMP_RAG_PROVIDER`, `RKMMP_RAG_LLM_PORT` | `local` by default, or `deepseek`. The local server listens on `127.0.0.1`, default port `8080` |
| `RKMMP_RAG_MODEL`, `DEEPSEEK_API_KEY`, `RKMMP_DEEPSEEK_POLICY`, `RKMMP_DEEPSEEK_LEDGER` | DeepSeek Flash, local API key, JSON budget policy and SQLite ledger. See the [generation configuration](docs/architecture.md#генерация) |
| `RKMMP_STUDY_ARCHIVE`, `RKMMP_STUDY_CORPUS`, `RKMMP_CORPUS_TRANSFER_APPROVED` | Research archive and corpus paths and a corpus transfer approval flag for research commands |

## Run the applications

For audio uploads in OIDC mode, configure access and [initialize the queue and start the worker](docs/production.md). Run these commands in a dedicated terminal with the same private root.

~~~powershell
& $python -m src.job_worker --initialize
& $python -m src.job_worker --export-queue
~~~

The web applications require OIDC by default. Follow the [access guide](docs/access.md) for deployment or set `RKMMP_AUTH_MODE=demo` on loopback to view built-in synthetic examples. Use a test account and a separate storage root for the upload and generation walkthroughs.

**Audio or video.** Upload a recording, choose a device and start processing. Use the results tab to review and export the transcript. The CLI takes the path to your own recording and writes three formats to the results directory.

```powershell
& $python -m streamlit run app.py
& $python cli.py ".\inputs\recording.wav" --model small --device cpu --num-speakers 2
```

Omit `--num-speakers` to infer a speaker count. `auto` can fall back to CPU on CUDA failures. Explicit `cuda` reports the failure.

**RAG.** Open the documents panel, upload and index one of the [synthetic files](examples/README.md), enter a question, and choose BM25 with 5 results for the evaluated working configuration. Leave generation unchecked to inspect the retrieved passages locally.

```powershell
& $python -m streamlit run rag_app.py
```

## Testing and results

```powershell
& $python -B -m pytest -q -p no:cacheprovider
& $python -B -m pytest -q tests/test_rag.py tests/test_rag_generation.py tests/test_deepseek.py tests/test_judge_e5.py
```

The tests use synthetic data and mocked model calls. For separate RAGAS evaluation, install `requirements-study.txt` in a fresh virtual environment, run `python -m rag_study.ragas_adapter --help` and provide inputs as described in the [evaluation report](docs/evaluation.md). The core and research environments pin different NumPy versions.

On the archived three-document corpus, post-packing Evidence Recall was 77.19% for BM25+C1 and 88.60% for Dense+C0 at K=5, across 57 labeled pairs. The four-document corpus yielded 76.32% and 86.84%, respectively, across 57 labeled pairs. The improvement in coverage did not establish better final answers. The working configuration remains BM25+C1/K=5 with DeepSeek Flash grounded v1. See the [evaluation report](docs/evaluation.md) for per-metric denominators and limitations.

Short utterances, overlapping speech and difficult recordings can cause ASR omissions, timestamp errors and incorrect speaker assignments. Retrieval may omit necessary evidence. A valid citation identifier can still point to a passage that fails to support a claim or its speaker attribution. Independent human acceptance remains incomplete.

## Data privacy

Audio processing runs locally. Uploaded recordings, intermediate results, transcripts and the document index are kept in the configured local directories and may require restricted access. When you select DeepSeek and explicitly consent to generation, the question and selected passages are transferred to the external provider. The repository includes synthetic examples and aggregate evaluation results. Keep real data, credentials and logs outside Git.
