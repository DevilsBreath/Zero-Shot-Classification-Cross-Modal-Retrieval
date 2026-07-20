"""
Download BiomedCLIP into a local 'model/' folder instead of the default
~/.cache/huggingface location.

Two ways this is done below:
  1. snapshot_download() -- pulls the raw repo files into an explicit
     local_dir so you can see/inspect them directly.
  2. load_biomedclip() -- loads the model for actual use, pointing
     open_clip at that same local folder.
"""

import os
from huggingface_hub import snapshot_download

MODEL_REPO = "microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
MODEL_DIR = "model/biomedclip"


def download_model():
    os.makedirs(MODEL_DIR, exist_ok=True)
    local_path = snapshot_download(
        repo_id=MODEL_REPO,
        local_dir=MODEL_DIR,
        local_dir_use_symlinks=False,  # actual files in MODEL_DIR, not symlinks to cache
    )
    print(f"Downloaded BiomedCLIP to: {local_path}")
    return local_path


def load_biomedclip(local_path=MODEL_DIR):
    """Load the model + tokenizer from the local folder (no re-download)."""
    from open_clip import create_model_from_pretrained, get_tokenizer

    model, preprocess = create_model_from_pretrained(f"hf-hub:{MODEL_REPO}", cache_dir=local_path)
    tokenizer = get_tokenizer(f"hf-hub:{MODEL_REPO}", cache_dir=local_path)
    return model, preprocess, tokenizer


if __name__ == "__main__":
    download_model()
    model, preprocess, tokenizer = load_biomedclip()
    print("Model loaded successfully from local folder.")