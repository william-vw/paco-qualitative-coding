from pathlib import Path
import argparse
import pandas as pd

def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input_csv", type=Path, help="input CSV")
    ap.add_argument("output_csv", type=Path, help="output CSV")
    args = ap.parse_args(argv)

    df = pd.read_csv(args.input_csv)

    keys = [ 'Study Citation', 'Predict', 'Recognize', 'Evaluate', 'Connect', 'Instruct', 'Support', 'Engage' ]
    role_map = { key: pd.Series([ pd.NA ] * len(df)) for key in keys }

    for i, row in df.iterrows():
        role_map['Study Citation'].iloc[i] = row['id']
        if not pd.isna(row['LLM']):
            for role in row['LLM'].split("|"):
                role_map[role].iloc[i] = "x"

    res = pd.DataFrame(role_map)

    res.to_csv(args.output_csv)

if __name__ == "__main__":
    main()
