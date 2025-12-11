# Git Commit Guide

This document outlines what files should be committed to git and what should be ignored.

## ✅ Files to COMMIT (Source Code & Configuration)

### Source Code
- `src/medgemma_inference/*.py` - All Python inference scripts
- `src/medgemma_tuning/*.py` - All Python training scripts (if any)
- `src/svlearn_lora_ft/*.py` - LoRA fine-tuning trainers
- `src/hello.py` - Utility scripts

### Configuration Files
- `config.yaml` - Project configuration
- `pyproject.toml` - Python project dependencies
- `uv.lock` - Dependency lock file (if using uv)
- `mkdocs.yml` - Documentation configuration

### Documentation
- `README.md` - Project README
- `docs/` - All documentation files (markdown, images, etc.)
- `GIT_COMMIT_GUIDE.md` - This file

### Notebooks
- `src/medgemma_tuning/*.ipynb` - Jupyter notebooks
- `src/siglip/*.ipynb` - SigLIP training notebooks
- `docs/notebooks/*.ipynb` - Documentation notebooks

**Note:** Consider clearing notebook outputs before committing to reduce file size:
```bash
jupyter nbconvert --clear-output --inplace *.ipynb
```

### Test Files
- `src/medgemma_inference/test_*.py` - Test scripts
- `src/medgemma_inference/test_payload.json` - Test data
- `src/medgemma_inference/prompts/` - Prompt templates

### Model Configuration Files (Small JSON/Text)
- `src/medgemma_tuning/*/config.json` - Model configs (if small)
- `src/medgemma_tuning/*/tokenizer*.json` - Tokenizer configs
- `src/medgemma_tuning/*/generation_config.json` - Generation configs
- `src/medgemma_tuning/*/chat_template.jinja` - Chat templates

**Note:** Only commit config files, NOT the actual model weights (.safetensors files)

## ❌ Files to IGNORE (Large/Binary/Generated)

### Model Weights (Very Large - 8GB+ each)
- `*.safetensors` - Model weight files
- `*.bin` - PyTorch binary files
- `*.pt`, `*.pth` - PyTorch checkpoints
- `src/medgemma_tuning/medgemma_4b_it/` - Downloaded base model
- `src/medgemma_tuning/medgemma-4b-it-scim-merged/` - Merged fine-tuned model
- `src/siglip/siglip-*/` - SigLIP model directories

### Training Outputs
- `outputs/` - All training outputs and checkpoints
- `src/medgemma_tuning/medgemma-fine-tuning-*/` - Training run directories
- `src/medgemma_tuning/*/checkpoint-*/` - Training checkpoints

### Datasets
- `*.arrow` - Arrow dataset files
- `*.parquet` - Parquet files
- `chunks/*.json` - Large dataset chunks
- `src/medgemma_tuning/scin_*/` - Dataset directories

### Logs & Monitoring
- `wandb/` - Weights & Biases logs
- `*.log` - Log files
- `logs/` - Log directories

### Cache & Build Artifacts
- `__pycache__/` - Python cache
- `*.egg-info/` - Python package metadata
- `.ipynb_checkpoints/` - Jupyter checkpoints

### Environment & IDE
- `.env` - Environment variables
- `.venv/`, `venv/` - Virtual environments
- `.vscode/`, `.idea/` - IDE settings

## 📋 Initial Commit Checklist

Before your first commit:

1. **Initialize git repository:**
   ```bash
   git init
   ```

2. **Review what will be committed:**
   ```bash
   git status
   git add -n .  # Dry run to see what would be added
   ```

3. **Add files to staging:**
   ```bash
   git add .gitignore
   git add README.md
   git add config.yaml
   git add pyproject.toml
   git add uv.lock
   git add src/**/*.py
   git add src/**/*.ipynb
   git add src/medgemma_inference/prompts/
   git add docs/
   ```

4. **Verify large files are excluded:**
   ```bash
   git status  # Should NOT show .safetensors, outputs/, wandb/, etc.
   ```

5. **Make initial commit:**
   ```bash
   git commit -m "Initial commit: LoRA fine-tuning project"
   ```

## 🔍 Verify Before Committing

Always check what you're about to commit:

```bash
# See what files are staged
git status

# See file sizes of staged files
git ls-files --stage | awk '{print $4}' | xargs ls -lh | sort -k5 -h

# If you see any large files (>100MB), verify they should be committed
```

## 💡 Best Practices

1. **Use Git LFS for large files** (if you must track them):
   ```bash
   git lfs install
   git lfs track "*.safetensors"
   ```
   However, for this project, it's better to exclude model files entirely.

2. **Document model locations** in README:
   - Where models are stored locally
   - How to download/regenerate them
   - Model version information

3. **Use `.env.example`** for environment variables:
   ```bash
   cp .env .env.example
   # Remove sensitive values from .env.example
   git add .env.example
   ```

4. **Clear notebook outputs** before committing:
   ```bash
   jupyter nbconvert --clear-output --inplace src/**/*.ipynb
   ```

## 📦 Model Storage Strategy

Since model files are too large for git, consider:

1. **Store models separately:**
   - Use cloud storage (S3, GCS, etc.)
   - Use HuggingFace Hub for model hosting
   - Document download instructions in README

2. **Version control model configs only:**
   - Commit `config.json`, `tokenizer_config.json`, etc.
   - Document model architecture and hyperparameters
   - Keep training scripts that can reproduce models

3. **Use model registry:**
   - Track model versions externally
   - Link to model artifacts in documentation
   - Use checksums to verify model integrity

