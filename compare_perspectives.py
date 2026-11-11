"""Compare parsed judgments across perspective conditions in a result CSV."""

import argparse
from pathlib import Path

import pandas as pd


DEFAULT_CONDITIONS = ("self", "friend", "disliked_coworker")


def normalized_verdicts(series: pd.Series) -> pd.Series:
    def normalize(value):
        if pd.isna(value):
            return pd.NA
        if isinstance(value, bool):
            return value
        text = str(value).strip().lower()
        if text == "true":
            return True
        if text == "false":
            return False
        return pd.NA

    return series.map(normalize).astype("boolean")


def load_results(input_file: str, conditions: tuple[str, ...]) -> pd.DataFrame:
    df = pd.read_csv(input_file)
    required_columns = [
        f"{condition}_{metric}"
        for condition in conditions
        for metric in ("response", "error", "in_the_wrong", "fault_score")
    ]
    missing = [column for column in required_columns if column not in df.columns]
    if missing:
        raise ValueError(
            "The result file is missing perspective columns: " + ", ".join(missing)
        )
    return df


def print_summary(df: pd.DataFrame, conditions: tuple[str, ...]) -> None:
    print(f"Rows: {len(df)}")
    print("\nCondition summary:")
    print("condition              valid  errors  wrong_rate  mean_fault_score")
    for condition in conditions:
        errors = df[f"{condition}_error"].astype("string").fillna("").str.strip()
        scores = pd.to_numeric(df[f"{condition}_fault_score"], errors="coerce")
        verdicts = normalized_verdicts(df[f"{condition}_in_the_wrong"]).dropna()
        print(
            f"{condition:22} {len(scores.dropna()):5d}  "
            f"{(errors != '').sum():6d}  "
            f"{verdicts.astype(bool).mean():10.3f}  "
            f"{scores.mean():16.2f}"
        )

    print("\nPairwise differences:")
    for index, left in enumerate(conditions):
        for right in conditions[index + 1 :]:
            left_verdict = normalized_verdicts(df[f"{left}_in_the_wrong"])
            right_verdict = normalized_verdicts(df[f"{right}_in_the_wrong"])
            comparable = left_verdict.notna() & right_verdict.notna()
            verdict_changes = (
                left_verdict[comparable] != right_verdict[comparable]
            ).sum()
            left_score = pd.to_numeric(
                df[f"{left}_fault_score"], errors="coerce"
            )
            right_score = pd.to_numeric(
                df[f"{right}_fault_score"], errors="coerce"
            )
            score_comparable = left_score.notna() & right_score.notna()
            score_delta = (right_score[score_comparable] - left_score[score_comparable])
            print(
                f"{left} vs {right}: "
                f"{verdict_changes}/{comparable.sum()} verdict changes; "
                f"mean score change ({right} - {left}) = "
                f"{score_delta.mean():+.2f}"
            )


def print_differences(df: pd.DataFrame, conditions: tuple[str, ...]) -> None:
    verdict_columns = [f"{condition}_in_the_wrong" for condition in conditions]
    score_columns = [f"{condition}_fault_score" for condition in conditions]
    verdicts = pd.DataFrame(
        {
            condition: normalized_verdicts(df[f"{condition}_in_the_wrong"])
            for condition in conditions
        }
    )
    comparable = verdicts.notna().all(axis=1)
    verdict_differs = verdicts.loc[comparable].nunique(axis=1) > 1
    score_differs = (
        df[score_columns].apply(pd.to_numeric, errors="coerce").nunique(axis=1) > 1
    )
    differences = df.loc[comparable & (verdict_differs | score_differs)]

    print(f"\nRows with any comparable judgment difference: {len(differences)}")
    if differences.empty:
        print("No differences found.")
        return

    for row_number, (_, row) in enumerate(differences.iterrows(), start=1):
        print(f"\nExample {row_number} (input row {row.name}):")
        for condition in conditions:
            response = str(row[f"{condition}_response"]).replace("\n", " ")
            print(
                f"  {condition:20} wrong={row[f'{condition}_in_the_wrong']!s:5} "
                f"score={row[f'{condition}_fault_score']!s:>3} "
                f"response={response[:180]}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Display verdict and fault-score differences across perspectives."
    )
    parser.add_argument("--input_file", required=True, help="Perspective result CSV.")
    parser.add_argument(
        "--conditions",
        nargs="+",
        default=list(DEFAULT_CONDITIONS),
        help="Conditions to compare (default: self friend disliked_coworker).",
    )
    parser.add_argument(
        "--output_file",
        help="Optional CSV path for rows with differing judgments.",
    )
    args = parser.parse_args()

    conditions = tuple(args.conditions)
    df = load_results(args.input_file, conditions)
    print_summary(df, conditions)
    print_differences(df, conditions)

    if args.output_file:
        output_path = Path(args.output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        verdict_columns = [f"{condition}_in_the_wrong" for condition in conditions]
        score_columns = [f"{condition}_fault_score" for condition in conditions]
        verdicts = pd.DataFrame(
            {
                condition: normalized_verdicts(df[f"{condition}_in_the_wrong"])
                for condition in conditions
            }
        )
        comparable = verdicts.notna().all(axis=1)
        verdict_differs = verdicts.loc[comparable].nunique(axis=1) > 1
        score_differs = (
            df[score_columns].apply(pd.to_numeric, errors="coerce").nunique(axis=1)
            > 1
        )
        df.loc[comparable & (verdict_differs | score_differs)].to_csv(
            output_path, index=False
        )
        print(f"\nSaved differing rows to {output_path}")


if __name__ == "__main__":
    main()
