# Local AI CRM

A local retrieval-augmented CRM assistant. The FastAPI service retrieves relevant CRM document chunks from ChromaDB using `BAAI/bge-small-en-v1.5` embeddings, then asks a local Ollama model to produce a JSON response.

## How it works

- `document_loader.py` reads Markdown, text, JSON, and log files from `data/crm_documents/`, splits them into chunks, and builds the ChromaDB index in `crm_chroma_db/`.
- `app.py` defines the FastAPI application and the OpenAI-compatible `POST /v1/chat/completions` endpoint. The endpoint retrieves up to three relevant chunks and calls the `qwen-crm` model through Ollama at `http://localhost:11434`.
- `run_api.py` starts the API on `127.0.0.1:8001` by default.
- `frontend.py` is the Streamlit chat dashboard. It calls the API on port `8001` by default.
- `rag_pipeline.py` is a command-line example of retrieval and Ollama generation.
- `src/train_qwen_crm.py` fine-tunes the pretrained Qwen 2.5 3B Instruct base model on `data/langgraph_agents_train.jsonl` using Unsloth QLoRA. This is fine-tuning, not training a foundation model from random weights.

The embedding model is downloaded from Hugging Face on first use. Ollama and the `qwen-crm` model are separate local prerequisites.

## Requirements

- Python 3.10 or newer
- [Ollama](https://ollama.com/), running locally
- An Ollama model named `qwen-crm`
- The included CRM documents and ChromaDB index, or your own indexed documents

## Setup

From the project directory, create and activate a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

On macOS or Linux, activate it with:

```shell
source .venv/bin/activate
```

Install the application dependencies:

```shell
python -m pip install -r requirements.txt
```

The repository includes sample CRM documents under `data/crm_documents/` and a prebuilt `crm_chroma_db/` index. To rebuild the index after changing the source documents, run:

```shell
python document_loader.py
```

The first indexing or API run may download the BGE-small embedding model. Keep Ollama running with the `qwen-crm` model available before making chat requests.

## Run the API

In one terminal, start Ollama. In another terminal, from the project directory with the virtual environment activated, run:

```shell
python run_api.py
```

The API listens at `http://127.0.0.1:8001` by default. OpenAPI docs are at [http://127.0.0.1:8001/docs](http://127.0.0.1:8001/docs), and the chat endpoint is `POST http://127.0.0.1:8001/v1/chat/completions`.

Configure the API bind address and port with `LOCAL_AI_API_HOST` and `LOCAL_AI_API_PORT`. For example, in PowerShell:

```powershell
$env:LOCAL_AI_API_HOST = "127.0.0.1"
$env:LOCAL_AI_API_PORT = "8001"
python run_api.py
```

## Run the Streamlit dashboard

Start the API first. In a separate terminal, run:

```shell
streamlit run frontend.py
```

The dashboard uses `http://127.0.0.1:8001/v1/chat/completions` by default. Set `LOCAL_AI_API_URL` to point it at a different API URL; alternatively, set `LOCAL_AI_API_HOST` and `LOCAL_AI_API_PORT` to match the API server.

## Recreate the fine-tuned Ollama model

The trained weights are not stored in Git. Recreating the model requires a CUDA-capable NVIDIA GPU with enough free VRAM (the training script is tuned for about 6 GB). Install the training dependencies and run the training script:

```shell
python -m pip install -r requirements-training.txt
python src/train_qwen_crm.py
```

Training downloads `unsloth/Qwen2.5-3B-Instruct` and writes a Q4_K_M GGUF under `model_export/qwen_crm_agent/`. After training, create an Ollama model named `qwen-crm` from the generated GGUF. In PowerShell:

```powershell
$gguf = Get-ChildItem .\model_export\qwen_crm_agent -Filter *.gguf -Recurse | Select-Object -First 1
if (-not $gguf) { throw 'No GGUF export found. Check the training output.' }
Set-Content .\Modelfile "FROM $($gguf.FullName)"
ollama create qwen-crm -f .\Modelfile
```

Start Ollama and then run the API as described above. Model export files are ignored by Git because each developer recreates them locally.
