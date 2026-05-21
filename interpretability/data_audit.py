"""
Data quality audit for the PStance dataset.
Usage: python data_audit.py --data_dir data/
"""
import argparse
import re
from pathlib import Path
import pandas as pd
import numpy as np

TARGETS = ['trump', 'biden', 'bernie']
TARGET_KEYWORDS = {
    'trump':  ['trump', 'donald'],
    'biden':  ['biden', 'joe'],
    'bernie': ['bernie', 'sanders'],
}


def load_data(data_dir):
    data = {}
    for target in TARGETS:
        data[target] = {}
        for split in ['train', 'val', 'test']:
            path = Path(data_dir) / f'raw_{split}_{target}.csv'
            if path.exists():
                data[target][split] = pd.read_csv(path)
                print(f"  loaded {path.name}: {len(data[target][split])} rows")
    return data


def check_balance(data):
    print("\n--- Class Balance ---")
    for target in TARGETS:
        for split, df in data[target].items():
            counts = df['Stance'].value_counts()
            favor, against = counts.get('FAVOR', 0), counts.get('AGAINST', 0)
            total = len(df)
            balance = min(favor, against) / max(favor, against) if max(favor, against) else 0
            flag = "OK" if balance >= 0.6 else "IMBALANCED"
            print(f"  {target}/{split}: FAVOR={favor} AGAINST={against} balance={balance:.0%} {flag}")


def check_leakage(data):
    print("\n--- Target Name Leakage ---")
    for target in TARGETS:
        for split in ['train', 'test']:
            if split not in data[target]:
                continue
            df = data[target][split]
            pattern = '|'.join(TARGET_KEYWORDS[target])
            pct = df['Tweet'].str.lower().str.contains(pattern, regex=True).mean() * 100
            flag = "HIGH (expected)" if pct > 80 else "OK"
            print(f"  {target}/{split}: {pct:.0f}% tweets mention target — {flag}")


def check_duplicates(data):
    print("\n--- Duplicates ---")
    total_dups = 0
    for target in TARGETS:
        for split in ['train', 'test']:
            if split not in data[target]:
                continue
            n = data[target][split].duplicated('Tweet').sum()
            if n:
                print(f"  {target}/{split}: {n} duplicates")
                total_dups += n
    print(f"  Total exact duplicates: {total_dups}")


def check_vocab(data):
    print("\n--- Vocabulary Stats ---")
    for target in TARGETS:
        if 'train' not in data[target]:
            continue
        df = data[target]['train']
        lengths = df['Tweet'].str.len()
        tokens = [t for tweet in df['Tweet'] for t in re.findall(r'\w+', str(tweet).lower())]
        print(f"  {target}: avg_len={lengths.mean():.0f} vocab={len(set(tokens))} "
              f"hashtags={df['Tweet'].str.count(r'#\w+').sum()}")


def main(args):
    print("=== PStance Data Audit ===\n")
    data = load_data(args.data_dir)
    check_balance(data)
    check_leakage(data)
    check_duplicates(data)
    check_vocab(data)
    print("\nDone.")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', required=True)
    main(parser.parse_args())
