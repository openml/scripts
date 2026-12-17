# Goal:
# Tool to list existing datasets, and for each dataset:
# - check if the openml dataset url is a redirect (if the PhP api serves the files, it is not a
#   redirect)
# - if it is not a redirect:
#       - check if the arff file is already present on S3. If not, upload it.
#       - create a SQL command to update the db. You'll have to apply these commands yourself.

import argparse
import hashlib
import math
import os
import time
import typing
from pathlib import Path

import openml
import requests
from loguru import logger
from openml import OpenMLDataset

from s3_helper import create_s3_client, file_exists

if typing.TYPE_CHECKING:
    from types_boto3_s3.client import S3Client

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--min-id",
        type=int,
        required=False,
        default=None,
        help="The dataset id to start from (incl)"
    )
    parser.add_argument(
        "--max-id",
        type=int,
        required=False,
        default=None,
        help="The dataset id to stop at (incl)"
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="A directory to write the results to"
    )
    return parser.parse_args()


def _format_dataset_directory(dataset_id: int) -> str:
    bracket = dataset_id // 10000
    return f"{bracket:04d}/{dataset_id:04d}"



def _dataset_ids(min_: int|None, max_=int|None) -> list[int]:
    dids_active = openml.datasets.list_datasets(output_format="dataframe")["did"].to_list()
    dids_deactivated = openml.datasets.list_datasets(output_format="dataframe",
                                                     status="deactivated")["did"].to_list()
    min_ = min_ if min_ is not None else 0
    max_ = max_ if max_ is not None else math.inf
    return sorted([did for did in dids_active + dids_deactivated if min_ <= did <= max_])

def _is_dataset_already_a_redirect_or_private(d: OpenMLDataset) -> bool:
    if not d.url:
        msg = f"Dataset {d.dataset_id} url not found in OpenML"
        raise ValueError(msg)
    url = (d.url
           .replace("https://openml.org/", "https://www.openml.org/")
           .replace("https://api.openml.org/data/", "https://www.openml.org/data/")
    )  # avoid redirects that say nothing about our
    response = requests.head(url, allow_redirects=False)
    if response.is_redirect:
        location = response.headers.get('Location')
        logger.debug(f"Dataset {d.dataset_id} is already a redirect to {location}. So it is either "
                     f"already on s3, external (e.g., HuggingFace), or is a link to another "
                     f"OpenML dataset. In any case, we are not uploading it to s3.")
        return True
    elif response.status_code == 403:
        logger.debug(f"Dataset {d.dataset_id} is private, so should not be uploaded to s3.")
        return True
    elif response.status_code == 200:
        logger.debug(f"Dataset {d.dataset_id} could be accessed, but is currently not on s3.")
        return False
    raise ValueError(f"Unexpected response code for dataset {d.dataset_id}: {response.status_code}")


def _get_local_md5(file_path: str | None) -> str | None:
    if file_path is None:
        return None
    hash_md5 = hashlib.md5()
    with open(file_path, "rb") as f:
        while chunk := f.read(8192):
            hash_md5.update(chunk)
    return hash_md5.hexdigest()


def _upload_dataset_arff_to_s3(s3_client: "S3Client", dataset_id) -> str:
    s3_path = _format_dataset_directory(dataset_id) + f"/dataset_{dataset_id}.arff"
    s3_url = f"https://www.openml.org/s3/datasets/{s3_path}"
    if file_exists(s3_client, "datasets", s3_path):
        logger.debug(f"Arff file for dataset {dataset_id} was already uploaded to s3, skipping...")
        return s3_url

    logger.debug(f"Downloading arff of {dataset_id} from openml...")
    os.environ["OPENML_SKIP_PARQUET"] = "true"
    dataset = openml.datasets.get_dataset(dataset_id, download_data=True, force_refresh_cache=True)

    arff_path = dataset.data_file
    if arff_path is None:
        raise ValueError(f"No arff file found for dataset {dataset_id}!")
    if Path(arff_path).suffix is None or Path(arff_path).suffix != ".arff":
        raise ValueError(f"Unexpected extension: {Path(arff_path).suffix} for dataset {dataset_id}")
    s3_path = _format_dataset_directory(dataset_id) + f"/dataset_{dataset_id}.arff"
    logger.debug(f"Checking checksum of {dataset_id}")
    expected_checksum = dataset.md5_checksum
    actual_checksum = _get_local_md5(arff_path)
    if actual_checksum != expected_checksum:
        raise ValueError(f"Checksum of dataset {dataset_id} does not match")
    logger.info(f"Uploading arff of {dataset_id} to s3: {s3_path}...")
    s3_client.upload_file(Filename=arff_path, Bucket="datasets", Key=s3_path)
    logger.debug(f"Uploading arff of {dataset_id} to s3: {s3_path} done")
    logger.debug(f"Removing {arff_path} from local cache, to free up room")
    Path(arff_path).unlink()
    return s3_url

def main():
    args = parse_args()
    output_dir = args.output
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "commands.sql").unlink(missing_ok=True)
    dids = _dataset_ids(min_=args.min_id, max_=args.max_id)
    logger.info(f"Found total of {len(dids)} datasets")

    s3_client = create_s3_client()
    logger.info(f"Starting the main loop of checking each dataset")
    for i, did in enumerate(dids):
        try:
            logger.debug(f"Retrieving metadata for dataset {did}")
            d = openml.datasets.get_dataset(did, download_data = False, download_qualities=False)
            if i % 99 == 0:
                logger.info(f"Finished checking dataset {i + 1} / {len(dids)} datasets...")
            if not _is_dataset_already_a_redirect_or_private(d):
                s3_url = _upload_dataset_arff_to_s3(s3_client, did)
                statement = f"""UPDATE openml.file f
    INNER JOIN openml_expdb.dataset d ON d.file_id = f.id
SET f.filepath="{s3_url}", f.type="url"
WHERE d.did={did} AND f.type="dataset";"""
                logger.debug(f"Writing statement for sql update for {did}...")
                with open(output_dir / "commands.sql", "a", encoding="utf-8") as f:
                    print(statement, file=f)
        except Exception as e:
            logger.error(f"Exception while checking dataset {did}: {str(e)}")
        time.sleep(0.2) # being nice to our api, avoiding rate limiting
    logger.info("Done")

if __name__ == '__main__':
    main()
