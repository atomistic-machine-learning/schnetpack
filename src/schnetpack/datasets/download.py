"""Helpers shared by the dataset classes that download files."""

import hashlib
import logging
import os
from urllib import request as request

from tqdm import tqdm

pbar = None


def show_progress(block_num: int, block_size: int, total_size: int):
    """
    progress callback for files downloads
    """
    global pbar
    if pbar is None:
        pbar = tqdm(total=total_size, unit="B", unit_scale=True, unit_divisor=1024)

    downloaded = block_num * block_size
    if downloaded < total_size:
        # tqdm tracks a cumulative total, urlretrieve reports absolute progress
        pbar.update(downloaded - pbar.n)
    else:
        pbar.close()
        pbar = None


def md5sum(path: str) -> str:
    """
    md5 checksum of a file, read in chunks so that large files do not have to fit
    into memory.
    """
    md5 = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(2**24), b""):
            md5.update(chunk)
    return md5.hexdigest()


def download_and_check(url: str, target_path: str, checksum: str):
    """
    Download file from url to tar_path and check md5 checksum.
    """
    file_name = url.split("/")[-1]

    if os.path.exists(target_path):
        if md5sum(target_path) == checksum:
            logging.info(
                f"File {file_name} already exists and has correct checksum. Skipping download."
            )
            return
        logging.info(
            f"File {file_name} already exists but has wrong checksum. Redownloading."
        )
        os.remove(target_path)

    logging.info(f"Downloading {url} ...")
    request.urlretrieve(url, target_path, show_progress)

    if md5sum(target_path) != checksum:
        raise RuntimeError(
            f"Checksum of downloaded file {file_name} does not match. Please try again."
        )
    logging.info("Done.")
