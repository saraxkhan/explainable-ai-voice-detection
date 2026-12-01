import os
import pandas as pd
import build_manifest

def test_manifest_structure():
    assert os.path.exists("manifest.csv"), "manifest.csv must exist"
    df = pd.read_csv("manifest.csv")
    required_cols = ["path", "label", "speaker", "generator", "source_dataset", "split", "condition"]
    for col in required_cols:
        assert col in df.columns, f"Missing required column {col}"
    assert len(df) > 0, "manifest.csv cannot be empty"

def test_selection_seen_exclusion():
    df = pd.read_csv("manifest.csv")
    selection = df[df["split"] == "selection_seen"]
    assert len(selection) == 8, f"Expected exactly 8 selection_seen clips, found {len(selection)}"
    assert set(selection["label"].unique()) == {"real", "fake"}

def test_test_split_unseen_generators():
    df = pd.read_csv("manifest.csv")
    test_gens = set(df[df["split"] == "test"]["generator"].unique())
    val_gens = set(df[df["split"] == "val"]["generator"].unique())
    # A07-A19 must be in test and NOT in val
    asv_test_attacks = {f"A{i:02d}" for i in range(7, 20)}
    asv_val_attacks = {f"A{i:02d}" for i in range(1, 7)}
    for att in asv_test_attacks:
        assert att in test_gens, f"Attack {att} should be present in test split"
        assert att not in val_gens, f"Attack {att} should NOT be present in val split"
    for att in asv_val_attacks:
        assert att in val_gens, f"Attack {att} should be present in val split"
        assert att not in test_gens, f"Attack {att} should NOT be present in test split"
