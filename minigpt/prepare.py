"""Download Tiny Shakespeare and write token files.

python -m minigpt.prepare                  # character level -> data/shakespeare_char
python -m minigpt.prepare --tokenizer bpe  # GPT-2 BPE        -> data/shakespeare_bpe
"""

from __future__ import annotations

import argparse

from .data import prepare


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tokenizer", choices=["char", "bpe"], default="char")
    p.add_argument("--out", help="output folder (default data/shakespeare_<tokenizer>)")
    args = p.parse_args(argv)
    out = args.out or f"data/shakespeare_{args.tokenizer}"
    stats = prepare(out, args.tokenizer)
    print(
        f"{out}: vocab {stats['vocab_size']:,}, train {stats['train_tokens']:,} tokens, "
        f"val {stats['val_tokens']:,} tokens"
    )


if __name__ == "__main__":
    main()
