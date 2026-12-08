"""Open the translator with Data Studio (record, review, delete samples and retrain)."""
import sys

from app import main

if __name__ == "__main__":
    sys.exit(main(["--studio", *sys.argv[1:]]))
