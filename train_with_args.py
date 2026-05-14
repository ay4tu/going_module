"""Compatibility CLI entry point — same as train.py.

Kept so that the TA's `python train.py --epochs 5 --lr 0.001` command and
historical `python train_with_args.py` invocations both work. Implementation
delegates to train.py.
"""
from train import main


if __name__ == "__main__":
    main()
