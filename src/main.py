"""Command-line entry point for the Student Attendance Portal."""
import argparse
import logging
import sys
from .attendance import run_pipeline, DataValidationError


def main():
    parser = argparse.ArgumentParser(description="Analyze Student Attendance Portal records.")
    parser.add_argument("--input", help="Path to an existing attendance CSV file.")
    parser.add_argument("--settings", default="config/settings.json", help="Settings JSON path.")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    try:
        result = run_pipeline(args.input, args.settings)
    except (DataValidationError, FileNotFoundError, RuntimeError, ValueError) as exc:
        logging.error("%s", exc)
        return 1
    print("Student Attendance Portal completed successfully.")
    print(f"Records processed: {result['performance']['records_processed']:,}")
    print(f"Elapsed seconds: {result['performance']['elapsed_seconds']}")
    print(f"Records/second: {result['performance']['records_per_second']}")
    print(f"Outputs: {result['output_dir']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
