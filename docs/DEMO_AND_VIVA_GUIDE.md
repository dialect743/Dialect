# Malayalam Dialect-Based Speech Processing System — Demo & Viva Guide

## 1. Pre-Demo Checklist
1. Run the readiness audit:
   ```powershell
   backend\.venv\Scripts\python.exe scripts/demo_preflight.py
   ```
2. Start Backend (`d:\Dialect\backend`):
   ```powershell
   .\.venv\Scripts\python.exe -m uvicorn app.main:app --reload --reload-dir app --port 8000
   ```
3. Start Frontend (`d:\Dialect\frontend`):
   ```powershell
   npm run dev
   ```
4. Open `http://localhost:5173/`.

---

## 2. 5-Minute Live Demo Script
1. **System Status Bar:** Point out GPU/VRAM status, active queue mode (`LOCAL`), and the active Whisper backbone (`sajilck/whisper-small-malayalam-v2`).
2. **Audio Input:** Record a short Malayalam dialect phrase (or upload a `.wav`) and click **Process Audio**.
3. **Live 5-Stage Progress:** Show the progress bar advancing through Stage 1 (VAD) → Stage 2 (LID) → Stage 3 (LoRA ASR) → Stage 4 (IndicBART-SS) → Stage 5 (VITS TTS).
4. **Results & Audio Comparison:** Highlight the detected dialect probabilities, side-by-side **Level 1 Verbatim** vs **Standard Literary Malayalam**, and use **Compare Audio** to play Original Input vs Stage 1 Cleaned vs Stage 5 Standard Malayalam.
5. **Human-in-the-Loop DPO:** Edit the normalized text and click **Save Correction for DPO** to store a `(x, y_w, y_l)` preference pair in SQLite.
6. **Dual-Whisper Switcher & Benchmarks:** Switch to `openai/whisper-large-v3-turbo` in the header dropdown, open **Recent Runs** to compare past results, and open **Benchmarks** to view `eval_report*.json` metrics.
7. **Dataset Collector Tab:** Switch to **Dataset Collector** to show per-dialect clip/speaker counts and live pre-labeled recording into `dataset/metadata.csv`.

---

## 3. Cloud Training Workflow (Colab / Kaggle)
1. Validate dataset locally: `python scripts/validate_dataset.py --strict`
2. Package bundle: `python scripts/build_dataset_bundle.py --include-dpo` → creates `storage/colab_bundle.zip`
3. Upload `notebooks/train_all_colab_kaggle.ipynb` + `colab_bundle.zip` to Google Colab / Kaggle (T4 16 GB) and run all cells.
4. Import trained weights locally:
   ```powershell
   backend\.venv\Scripts\python.exe scripts/import_trained_weights.py --zip path\to\trained_weights.zip
   ```
5. Generate report charts & LaTeX tables:
   ```powershell
   backend\.venv\Scripts\python.exe scripts/generate_benchmark_artifacts.py
   ```

---

## 4. Windows RTX 3050 (4 GB VRAM) Troubleshooting
| Issue | Cause | Fix |
| :--- | :--- | :--- |
| Slow inference / sysmem fallback | 4 GB VRAM exceeded when holding multiple models | Keep `LOW_VRAM_MODE=true`; `tasks.py` calls `torch.cuda.empty_cache()` between stages |
| CUDA OOM on `large-v3-turbo` | Large Whisper backbone on 4 GB GPU | Use `sajilck/whisper-small-malayalam-v2` locally or set `ASR_DEVICE=cpu` |
| `ffmpeg` not found | Missing binary on `PATH` | Install via `winget install Gyan.FFmpeg` and restart PowerShell |
| Celery worker crashes on Windows | Windows does not support prefork pool | Run Celery with `--pool=solo` (`celery -A app.celery_app worker --pool=solo -l info`) |

---

## 5. Technical Viva Q&A
- **Why `sajilck/whisper-small-malayalam-v2` locally vs `openai/whisper-large-v3-turbo`?**  
  `small-malayalam-v2` (~242M params) fits comfortably in 4 GB VRAM in FP16 and is already tuned for Malayalam, while `large-v3-turbo` can be trained on Colab T4 (16 GB) and swapped in via `ASR_BACKBONE_MODEL_ID` or `/api/system/asr-switch` for accuracy comparison.
- **Why LoRA on top-6 encoder blocks (`q_proj`, `v_proj`, `r=32`, `alpha=64`)?**  
  Lower encoder layers capture generic acoustic phonemes; the top 6 encoder attention blocks adapt acoustic-to-subword representations to regional Malayalam dialect shifts with `< 0.3%` trainable parameters.
- **Why separate Stage 2 (`WavLM-Base+ + BiLSTM + Multi-Head Attention`) from ASR?**  
  Acoustic dialect cues (prosody, vowel shifts, nasalization) are captured directly from raw waveforms before decoding, enabling clean LoRA adapter routing and a low-confidence (`< 0.50`) fallback to base Whisper.
- **Why is DPO strictly offline?**  
  DPO requires computing policy and reference sequence log-probabilities over `(x, y_w, y_l)` pairs and updating weights; keeping it offline ensures deterministic, low-latency live inference and safe human review of `FeedbackPair` corrections.
- **How is speaker data leakage prevented?**  
  Training scripts use `sklearn.model_selection.GroupShuffleSplit` grouped by `speaker_id` so the same speaker never appears in both train and validation splits.
