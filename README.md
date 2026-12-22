# Museum Search Engine (MUSE)

MUSE is a research prototype for searching museum digitized collections. The project combines BM25-based metadata search with several vision-language models and supports both text-to-image and image-to-image retrieval.

<p align="center">
  <img src="docs/muse_search.png" width="820" alt="MUSE search interface: model and index settings on the left, the text query 'still life with fruit' at the top, and the first three ranked results with title, artist, object type, and museum.">
</p>

*Text-to-image search in MUSE with OpenAI CLIP ViT-B/16 (the interface is in German). Object images: The Metropolitan Museum of Art and the Cleveland Museum of Art, open access.*

The following models are used in particular for the main evaluation of the bachelor's thesis:

- OpenAI CLIP ViT-B/16
- OpenCLIP ViT-B/16 LAION-2B
- SigLIP 2 Base Patch16 224
- BM25-based metadata search as the textual baseline

Additional model configurations are included in the backend model registry.

## Technology

### Backend

- Python
- FastAPI
- PyTorch
- Transformers
- OpenCLIP
- OpenAI CLIP
- pandas / NumPy
- rank-bm25
- pytest

### Frontend

- React
- TypeScript
- Vite
- Tailwind CSS
- Vitest

## Project Structure

```text
MUSE/
├── backend/
│   ├── app/                    # FastAPI, models, search, and evaluation
│   ├── data/                   # Catalogs and evaluation configuration
│   ├── scripts/                # Dataset restoration and index building
│   └── tests/                  # Backend tests
├── frontend/
│   ├── src/                    # React application
│   └── tests/                  # Frontend tests
├── start_muse.ps1              # Start on Windows PowerShell
└── start_muse.sh               # Start on Linux/macOS
```

## Requirements

- Python 3.10 or newer
- Node.js 18, 20, or 22+
- npm
- optionally, a CUDA-capable NVIDIA GPU for faster VLM index building

For CUDA, PyTorch is installed separately. The exact version can be adapted to the CUDA version available on the local system. The Windows configuration documented in the bachelor's thesis uses PyTorch 2.5.1 with CUDA 12.1.

## Installation on Windows PowerShell

Clone the repository and switch to the project directory:

```powershell
git clone https://github.com/Grungoos/Museum-Search-Engine.git
cd MUSE
```

Set up the backend:

```powershell
cd backend
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

Install PyTorch with CUDA 12.1:

```powershell
pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 `
  --index-url https://download.pytorch.org/whl/cu121
```

Install the remaining Python dependencies:

```powershell
pip install -r requirements.txt
```

Restore the dataset:

```powershell
python scripts\restore_appendix_dataset.py
```

Build the BM25 index:

```powershell
$env:PYTHONPATH=(Get-Location).Path
python scripts\build_bm25_baseline.py --force
```

Build the VLM indexes:

```powershell
python scripts\build_main_evaluation_indexes.py --build-missing
```

Run the backend tests:

```powershell
python -m pytest
```

Install and test the frontend:

```powershell
cd ..\frontend
npm ci
npm test
npm run build
cd ..
```

Start MUSE:

```powershell
.\start_muse.ps1
```

The following services are then available:

- User interface: `http://127.0.0.1:5173`
- FastAPI documentation: `http://127.0.0.1:8000/docs`

## Running on Linux or macOS

After setting up the backend and frontend, MUSE can be started with the following script:

```bash
chmod +x start_muse.sh
./start_muse.sh
```

## Tests

Backend:

```bash
cd backend
export PYTHONPATH="$PWD"
python -m pytest
```

Frontend:

```bash
cd frontend
npm test
```

## License

The MUSE source code developed for this project is licensed under the MIT License. See `LICENSE`.

The MIT License does not automatically apply to external model weights, datasets, museum images, or other third-party content. The respective licenses and terms of use of the original providers apply to those materials.
