# Chest X-Ray Analysis: Zero-Shot Classification & Cross-Modal Retrieval

A BiomedCLIP-based pipeline for zero-shot pathology classification and
text-image retrieval on chest X-rays, evaluated on the Open-I (Indiana
University) dataset.

## Overview

This project explores what a medical vision-language foundation model
(BiomedCLIP) can do on chest X-rays *without task-specific fine-tuning*,
and compares it against a supervised baseline trained on the same data.
It also builds a cross-modal retrieval system — given an image, retrieve
similar prior cases and their reports; given a text query, retrieve
matching images.

**Status:** in progress — [update this as you go: "Week 1 complete: data
pipeline + embeddings" / "Week 2: zero-shot classification results" / etc.]

## Motivation

Medical imaging datasets are expensive to label — radiologist time is
scarce and costly. Zero-shot approaches using pretrained vision-language
models are a genuinely open, relevant question: how much labeled data do
you actually need if you start from a model already pretrained on
biomedical image-text pairs? This project measures that tradeoff directly
rather than assuming it.

## Dataset

[Open-I / Indiana University Chest X-Ray Collection](https://openi.nlm.nih.gov/)
— ~7,470 chest X-ray images with ~3,955 associated radiology reports,
publicly available from the National Library of Medicine.

**Data is not included in this repo.** Download it yourself:

```bash
wget https://openi.nlm.nih.gov/imgs/collections/NLMCXR_png.tgz
wget https://openi.nlm.nih.gov/imgs/collections/NLMCXR_reports.tgz
tar -xzf NLMCXR_png.tgz -C images/
tar -xzf NLMCXR_reports.tgz -C reports/
```

## Pipeline

1. **`parse_openi.py`** — parses XML reports into a clean dataframe of
   image-report pairs with MeSH diagnostic labels.
2. **`download_biomedclip.py`** — downloads BiomedCLIP
   (`microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224`) into a
   local `model/` folder.
3. **`classify_view.py`** — zero-shot classifies each image as
   frontal/lateral view (Open-I's metadata doesn't reliably tag this),
   used to filter to a frontal-only subset.
4. **`compute_embeddings.py`** — batch-encodes the full corpus into
   BiomedCLIP image/text embeddings, saved to `embeddings.npz`.
5. *(next)* zero-shot classification against MeSH labels + supervised
   baseline comparison
6. *(next)* Chroma-backed cross-modal retrieval (image↔text)
7. *(next)* FastAPI + Gradio demo, deployed on Hugging Face Spaces

## Setup

```bash
pip install open_clip_torch huggingface_hub chromadb pandas pillow tqdm --break-system-packages
```

## Results

*[Fill in as you get them — don't leave this section aspirational.
Concrete numbers only:]*

| Task | Metric | Zero-shot | Supervised baseline |
|---|---|---|---|
| Pathology classification | Accuracy / F1 | TBD | TBD |
| Image→text retrieval | Recall@1/5/10 | TBD | — |
| Text→image retrieval | Recall@1/5/10 | TBD | — |

## Limitations

- BiomedCLIP's pretraining data doesn't exactly match Open-I's MeSH label
  taxonomy — some label mismatch is expected and discussed in Results.
- Frontal/lateral view classification is itself a zero-shot prediction
  (~[X]% spot-check accuracy) since Open-I metadata doesn't reliably tag
  view — see `classify_view.py`.
- Dataset scale (~3,300-3,600 usable pairs after cleaning) is small
  relative to larger clinical datasets (e.g. MIMIC-CXR); results should
  be read as a methodology demonstration, not a clinically validated
  system.
- No clinical validation — this is a portfolio/research project, not a
  diagnostic tool.

## License

Code in this repo: MIT (or your choice).
Open-I data is subject to NLM's own terms — this repo does not
redistribute the dataset; see download instructions above.

## Acknowledgments

- [BiomedCLIP](https://huggingface.co/microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224) (Microsoft)
- [Open-I / Indiana University Chest X-Ray Collection](https://openi.nlm.nih.gov/) (NLM)