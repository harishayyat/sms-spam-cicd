from pathlib import Path

import pandas as pd

from src.preprocess import preprocess_dataframe, run_preprocessing, split_stratified


def test_preprocess_maps_labels_and_removes_duplicates():
    sample = pd.DataFrame(
        {
            "label_raw": ["ham", "spam", "HAM", "spam", ""],
            "text_raw": [
                "Hey &amp; meet at 5",
                "WIN FREE CASH NOW",
                "Hey & meet at 5",  # duplicate after HTML unescape + whitespace norm
                "WIN FREE CASH NOW",  # exact duplicate
                "Empty label row",
            ],
        }
    )

    cleaned = preprocess_dataframe(sample)
    assert len(cleaned) == 2
    assert set(cleaned["label"].tolist()) == {0, 1}
    assert cleaned.loc[cleaned["label"] == 0, "text"].iloc[0] == "Hey & meet at 5"


def test_split_stratified_has_no_overlap():
    rows = []
    for i in range(100):
        rows.append({"text": f"Ham message number {i}", "label": 0})
    for i in range(40):
        rows.append({"text": f"Spam offer number {i}", "label": 1})
    df = pd.DataFrame(rows)

    train_df, val_df, test_df = split_stratified(df, random_state=42)
    assert len(train_df) + len(val_df) + len(test_df) == len(df)

    train_texts = set(train_df["text"])
    val_texts = set(val_df["text"])
    test_texts = set(test_df["text"])

    assert train_texts.isdisjoint(val_texts)
    assert train_texts.isdisjoint(test_texts)
    assert val_texts.isdisjoint(test_texts)


def test_run_preprocessing_end_to_end(tmp_path: Path):
    raw_file = tmp_path / "SMSSpamCollection"
    lines = []
    for i in range(70):
        lines.append(f"ham\tLegitimate message {i}\n")
    for i in range(30):
        lines.append(f"spam\tClaim prize {i}\n")
    raw_file.write_text("".join(lines), encoding="utf-8")

    out_dir = tmp_path / "processed"
    stats = run_preprocessing(input_path=raw_file, output_dir=out_dir, random_state=42)

    assert stats["raw_rows"] == 100
    assert stats["unique_clean_rows"] == 100
    assert abs(stats["train_rows"] - 70) <= 2
    assert stats["val_rows"] == 15
    assert abs(stats["test_rows"] - 15) <= 2
    assert (out_dir / "train.csv").exists()
    assert (out_dir / "val.csv").exists()
    assert (out_dir / "test.csv").exists()
