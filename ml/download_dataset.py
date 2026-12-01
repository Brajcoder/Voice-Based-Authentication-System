"""
Helper script to download an open-access multi-speaker evaluation dataset
(OpenSLR Mini-LibriSpeech dev-clean-2, CC BY 4.0) into data/eval_dataset/.
Used when VoxCeleb1 (D:\\vox1_test_wav) is not available locally.
"""

import os
import tarfile
import urllib.request

MINI_LIBRISPEECH_URL = "https://www.openslr.org/resources/31/dev-clean-2.tar.gz"


def get_project_root() -> str:
    return os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def download_mini_librispeech(target_dir: str | None = None) -> str:
    """
    Download and extract OpenSLR Mini-LibriSpeech (dev-clean-2) into target_dir.
    Returns the path to the extracted speaker directory (LibriSpeech/dev-clean-2).
    """
    if target_dir is None:
        target_dir = os.path.join(get_project_root(), "data", "eval_dataset")

    os.makedirs(target_dir, exist_ok=True)
    extracted_root = os.path.join(target_dir, "LibriSpeech", "dev-clean-2")

    if os.path.isdir(extracted_root) and any(
        os.path.isdir(os.path.join(extracted_root, d))
        for d in os.listdir(extracted_root)
    ):
        print(f"[Dataset] Already available at: {extracted_root}")
        return extracted_root

    archive_path = os.path.join(target_dir, "dev-clean-2.tar.gz")
    if not os.path.exists(archive_path):
        print(f"[Dataset] Downloading OpenSLR Mini-LibriSpeech from {MINI_LIBRISPEECH_URL}...")
        urllib.request.urlretrieve(MINI_LIBRISPEECH_URL, archive_path)
        print(f"[Dataset] Downloaded archive to {archive_path}")

    print(f"[Dataset] Extracting {archive_path} into {target_dir}...")
    with tarfile.open(archive_path, "r:gz") as tar:
        tar.extractall(path=target_dir, filter="data")

    if os.path.exists(archive_path):
        os.remove(archive_path)

    print(f"[Dataset] Extraction complete: {extracted_root}")
    return extracted_root


if __name__ == "__main__":
    download_mini_librispeech()
