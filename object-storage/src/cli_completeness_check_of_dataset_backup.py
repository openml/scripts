import argparse
import hashlib
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Iterable

import pandas as pd
from loguru import logger


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-files", "--files",
        type=Path,
        required=True,
        help="The file directory (without the bucket name). Expected directory inside this "
             "directory: \"datasets\""
    )
    parser.add_argument(
        "--openml-datasets-with-hashes",
        type=Path,
        required=True,
        help="""A file containing the output of
        SELECT d.did, f.md5_hash, f.filepath, f.filename_original FROM openml_expdb.dataset d
            LEFT JOIN openml.file f ON d.file_id = f.id
            WHERE d.url LIKE '%.openml\\.org%' 
                AND d.visibility = 'public' 
                AND f.access_policy = 'public'
        """
    )
    parser.add_argument(
        "-output", "--output",
        type=Path,
        required=True,
        help="A directory to write the results to"
    )
    return parser.parse_args()


def _format_dataset_directory(dataset_id: int) -> str:
    bracket = dataset_id // 10000
    return f"{bracket:04d}/{dataset_id:04d}"

@dataclass
class DatasetOnDisk:
    filename_arff: str | None = None
    filename_pq: str | None = None
    md5_hash_arff: str | None = None
    errors: str = ""

def get_local_md5(file_path: str | None) -> str | None:
    if file_path is None:
        return None
    hash_md5 = hashlib.md5()
    with open(file_path, "rb") as f:
        while chunk := f.read(8192):
            hash_md5.update(chunk)
    return hash_md5.hexdigest()

def dataset_on_disk(input_dir: Path, did: int):
    path = input_dir / "datasets" / _format_dataset_directory(did)
    result = DatasetOnDisk()
    if not path.exists():
        return result
    arff = list(path.glob("*.arff"))
    if len(arff) == 1:
        result.filename_arff = str(arff[0])
        result.md5_hash_arff = get_local_md5(result.filename_arff)
    elif len(arff) > 1:
        result.errors += "Multiple arff files found. "
    pqs = list(path.glob("*.pq"))
    if len(pqs) == 1:
        result.filename_pq = str(pqs[0])
    elif len(pqs) > 1:
        result.errors += "Multiple pq files found. "
    return result

def datasets_on_disk(input_dir: Path, datasets: Iterable[dict], total_size: int):
    for i, dataset in enumerate(datasets):
        if i > 0 and i % 100 == 0:
            logger.info(f"Processed {i} / {total_size} datasets")
        yield dataset_on_disk(input_dir=input_dir, did=int(dataset["did"]))


def datasets_check(input_dir: Path, datasets_with_hashes: Path) -> pd.DataFrame:
    with open(datasets_with_hashes, "r") as f:
        lines = f.read().splitlines()
        header = lines[0].split()
        if header != ["did", "md5_hash", "filepath", "filename_original"]:
            raise RuntimeError(f"Unexpected header: {header}")
        datasets = [{k:v for k, v in zip(header, row.split())} for row in lines[1:]]

    on_disk = datasets_on_disk(input_dir, datasets, len(lines) - 1)
    logger.info("Computing md5 for datasets...")
    return pd.DataFrame(d | asdict(o) for d, o in zip(datasets, on_disk))


def main():
    args = parse_args()
    output_dir = args.output
    output_dir.mkdir(parents=True, exist_ok=True)
    df_datasets = datasets_check(args.files, args.openml_datasets_with_hashes)
    df_datasets.to_csv(output_dir / "datasets.csv", index=False)
    logger.info("Done")

if __name__ == '__main__':
    main()
