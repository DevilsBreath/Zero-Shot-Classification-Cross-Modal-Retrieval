"""
Identify frontal vs. lateral view for each image using BiomedCLIP zero-shot
classification, and fill in / correct the 'view' column produced by
parse_openi.py.

Input:  openi_pairs.csv  (from parse_openi.py)
Output: openi_pairs_with_view.csv  (same columns, 'view' column updated)
"""

import torch
from PIL import Image
import pandas as pd
from tqdm import tqdm
from pathlib import Path

from download_biomedclip import load_biomedclip

INPUT_CSV = "openi_pairs.csv"
OUTPUT_CSV = "openi_pairs_with_view.csv"
BATCH_SIZE = 32

PROJECT_ROOT = Path(__file__).resolve().parent
DATASET_DIR = PROJECT_ROOT / "dataset"

VIEW_PROMPTS = [
    "a frontal view chest X-ray",
    "a lateral view chest X-ray",
]
VIEW_LABELS = ["frontal", "lateral"]


def resolve_image_path(image_path):
    path = Path(image_path)
    candidates = [
        path,
        PROJECT_ROOT / path,
        DATASET_DIR / path,
        DATASET_DIR / path.name,
    ]

    for candidate in candidates:
        if candidate.exists():
            return candidate

    return path


def classify_views(df, model, preprocess, tokenizer, device):
    model = model.to(device).eval()

    text_tokens = tokenizer(VIEW_PROMPTS).to(device)
    with torch.no_grad():
        text_features = model.encode_text(text_tokens)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)

    predicted_views = []
    confidences = []

    paths = df["image_path"].tolist()

    for start in tqdm(range(0, len(paths), BATCH_SIZE), desc="Classifying view"):
        batch_paths = paths[start:start + BATCH_SIZE]
        batch_tensors = []
        valid_idx = []

        for i, p in enumerate(batch_paths):
            try:
                resolved_path = resolve_image_path(p)
                img = Image.open(resolved_path).convert("RGB")
                batch_tensors.append(preprocess(img))
                valid_idx.append(i)
            except Exception as e:
                print(f"  [skip] could not open {p}: {e}")

        if not batch_tensors:
            predicted_views.extend(["unknown"] * len(batch_paths))
            confidences.extend([0.0] * len(batch_paths))
            continue

        image_batch = torch.stack(batch_tensors).to(device)

        with torch.no_grad():
            image_features = model.encode_image(image_batch)
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
            similarity = (100.0 * image_features @ text_features.T).softmax(dim=-1)

        batch_preds = ["unknown"] * len(batch_paths)
        batch_confs = [0.0] * len(batch_paths)

        for j, idx in enumerate(valid_idx):
            top_prob, top_idx = similarity[j].max(dim=0)
            batch_preds[idx] = VIEW_LABELS[top_idx.item()]
            batch_confs[idx] = top_prob.item()

        predicted_views.extend(batch_preds)
        confidences.extend(batch_confs)

    df = df.copy()
    df["view"] = predicted_views
    df["view_confidence"] = confidences
    return df


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    df = pd.read_csv(INPUT_CSV)
    print(f"Loaded {len(df)} rows from {INPUT_CSV}")

    print("Loading BiomedCLIP...")
    model, preprocess, tokenizer = load_biomedclip()

    df = classify_views(df, model, preprocess, tokenizer, device)

    df.to_csv(OUTPUT_CSV, index=False)
    print(f"\nSaved {len(df)} rows with view predictions to {OUTPUT_CSV}")

    print("\nView distribution:")
    print(df["view"].value_counts())

    print("\nLow-confidence predictions worth spot-checking by eye (confidence < 0.7):")
    low_conf = df[df["view_confidence"] < 0.7]
    print(f"  {len(low_conf)} rows below 0.7 confidence ({len(low_conf) / len(df) * 100:.1f}%)")
    print(low_conf[["image_id", "view", "view_confidence"]].head(10))


if __name__ == "__main__":
    main()