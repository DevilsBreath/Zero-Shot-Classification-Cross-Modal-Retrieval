"""
Parse Open-I (Indiana University Chest X-ray) XML reports into a clean
dataframe of image-report pairs with MeSH labels.

Expects:
  reports/  -- directory of *.xml report files (from NLMCXR_reports.tgz)
  Images/   -- directory of *.png images (from NLMCXR_png.tgz)

Output:
  openi_pairs.csv with columns:
    image_id, image_path, view, findings, impression, mesh_labels
"""

import os
import glob
import xml.etree.ElementTree as ET
import pandas as pd

REPORTS_DIR = "reports"
IMAGES_DIR = "Images"
OUTPUT_CSV = "openi_pairs.csv"

FRONTAL_ONLY = True  # keep only frontal-view images per report


def get_section_text(root, label):
    """Pull AbstractText content for a given section label (FINDINGS / IMPRESSION)."""
    for abstract in root.iter("AbstractText"):
        if abstract.get("Label", "").upper() == label:
            return (abstract.text or "").strip()
    return ""


def get_mesh_labels(root):
    """Collect MeSH major/minor terms listed under MeSH tag."""
    labels = []
    for mesh in root.iter("MeSH"):
        for tag in ("major", "minor"):
            for el in mesh.findall(tag):
                if el.text:
                    labels.append(el.text.strip())
    # de-dup, keep order
    seen = set()
    out = []
    for l in labels:
        if l.lower() not in seen:
            seen.add(l.lower())
            out.append(l)
    return out


def get_image_entries(root):
    """
    Each report can reference multiple images via <parentImage id="...">.
    Try to read a view (frontal/lateral) from associated panel/caption text
    when present; otherwise fall back to filename heuristics later.
    """
    entries = []
    for img in root.iter("parentImage"):
        image_id = img.get("id")
        if not image_id:
            continue
        # Some XMLs annotate view under a nested <panel> or in the caption text
        view = None
        panel = img.find(".//panel")
        if panel is not None and panel.text:
            t = panel.text.lower()
            if "lateral" in t:
                view = "lateral"
            elif "frontal" in t or "pa" in t or "ap" in t:
                view = "frontal"
        entries.append((image_id, view))
    return entries


def guess_view_from_filename(image_id):
    """
    Fallback heuristic: Open-I image filenames often encode view as
    ..._IM-XXXX-YYYY.png where the last group (1 or 2) roughly corresponds
    to frontal/lateral, but this is NOT reliable on its own -- treat as
    a last-resort fallback only, and spot check results.
    """
    return "unknown"


def parse_reports(reports_dir):
    rows = []
    xml_files = sorted(glob.glob(os.path.join(reports_dir, "*.xml")))
    if not xml_files:
        raise FileNotFoundError(
            f"No .xml files found in '{reports_dir}'. "
            "Check that NLMCXR_reports.tgz was extracted here."
        )

    for path in xml_files:
        try:
            tree = ET.parse(path)
        except ET.ParseError as e:
            print(f"  [skip] failed to parse {path}: {e}")
            continue

        root = tree.getroot()
        findings = get_section_text(root, "FINDINGS")
        impression = get_section_text(root, "IMPRESSION")
        mesh_labels = get_mesh_labels(root)
        image_entries = get_image_entries(root)

        if not image_entries:
            continue
        if not findings and not impression:
            continue

        for image_id, view in image_entries:
            if view is None:
                view = guess_view_from_filename(image_id)
            rows.append(
                {
                    "image_id": image_id,
                    "image_path": os.path.join(IMAGES_DIR, f"{image_id}.png"),
                    "view": view,
                    "findings": findings,
                    "impression": impression,
                    "mesh_labels": "; ".join(mesh_labels),
                    "report_file": os.path.basename(path),
                }
            )

    df = pd.DataFrame(rows)
    return df


def clean_pairs(df):
    before = len(df)

    # drop rows where the image file doesn't actually exist on disk
    df = df[df["image_path"].apply(os.path.exists)].copy()
    after_exist = len(df)

    # drop rows with no usable report text at all
    df = df[(df["findings"].str.len() > 0) | (df["impression"].str.len() > 0)].copy()
    after_text = len(df)

    # drop rows with no MeSH labels (needed for classification ground truth)
    df = df[df["mesh_labels"].str.len() > 0].copy()
    after_labels = len(df)

    print(f"  parsed rows:              {before}")
    print(f"  after image-exists check: {after_exist}")
    print(f"  after text check:         {after_text}")
    print(f"  after mesh-label check:   {after_labels}")

    return df


def main():
    print(f"Parsing XML reports from '{REPORTS_DIR}'...")
    df = parse_reports(REPORTS_DIR)
    print(f"Raw parsed pairs: {len(df)}")

    df = clean_pairs(df)

    if FRONTAL_ONLY and "view" in df.columns and (df["view"] == "frontal").any():
        before = len(df)
        df = df[df["view"] != "lateral"].copy()
        print(f"  frontal-only filter applied: {before} -> {len(df)}")
    else:
        print(
            "  [note] view could not be reliably determined from XML for most "
            "entries -- FRONTAL_ONLY filter skipped. Inspect a few rows manually "
            "and adjust guess_view_from_filename() or filter later if you need "
            "a strict frontal-only subset."
        )

    df.to_csv(OUTPUT_CSV, index=False)
    print(f"\nSaved {len(df)} image-report pairs to '{OUTPUT_CSV}'")

    print("\nSample rows:")
    print(df.sample(min(5, len(df)))[["image_id", "view", "mesh_labels"]])


if __name__ == "__main__":
    main()