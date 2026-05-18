"""End-to-end real Stage 1 dataset rebuild from Hugging Face source files."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


HF_SOURCE_REPO_ID = "k2-fsa/LibriSpeech"
HF_SOURCE_FILES = ["train-clean-100.tar.gz", "train-clean-360.tar.gz"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download LibriSpeech from Hugging Face, rebuild the real Stage 1 dataset, and optionally upload it."
    )
    parser.add_argument("--source-repo-id", default=HF_SOURCE_REPO_ID, help="HF dataset repo containing raw LibriSpeech tarballs.")
    parser.add_argument("--source-root", required=True, help="Local directory for raw downloaded/extracted LibriSpeech.")
    parser.add_argument("--output-root", required=True, help="Output directory for rebuilt real Stage 1 manifests.")
    parser.add_argument("--target-repo-id", default="", help="Optional HF dataset repo to upload the rebuilt manifests to.")
    parser.add_argument("--hf-token", default="", help="Optional HF token. Falls back to HF_TOKEN if omitted.")
    parser.add_argument("--text-tokenizer", default="LiquidAI/LFM2.5-350M", help="HF text tokenizer/model name.")
    parser.add_argument("--codec", default="cosyvoice", help="Speech codec name. Real path should use cosyvoice.")
    parser.add_argument("--val-ratio", type=float, default=0.02, help="Validation ratio.")
    parser.add_argument("--num-workers", type=int, default=1, help="Workers for dataset build. Real codec path should stay at 1.")
    parser.add_argument("--limit", type=int, default=0, help="Optional utterance limit for a smaller sanity rebuild.")
    parser.add_argument("--skip-upload", action="store_true", help="Build the dataset locally but skip the HF upload step.")
    return parser.parse_args()


def download_from_hf(repo_id: str, filenames: list[str], output_root: Path, token: str) -> list[Path]:
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise RuntimeError("huggingface_hub is required to download the source LibriSpeech files from HF.") from exc

    output_root.mkdir(parents=True, exist_ok=True)
    downloaded_paths: list[Path] = []
    for filename in filenames:
        cached = Path(hf_hub_download(repo_id=repo_id, repo_type="dataset", filename=filename, token=token or None))
        target = output_root / filename
        if not target.exists() or target.stat().st_size != cached.stat().st_size:
            shutil.copy2(cached, target)
        print(f"hf_source_file repo={repo_id} file={filename} target={target}", flush=True)
        downloaded_paths.append(target)
    return downloaded_paths


def extract_tarballs(archives: list[Path], output_root: Path) -> None:
    for archive in archives:
        print(f"extract_start archive={archive}", flush=True)
        with tarfile.open(archive, "r:gz") as handle:
            handle.extractall(output_root)
        print(f"extract_done archive={archive}", flush=True)


def run_python_script(args: list[str]) -> None:
    command = [sys.executable, *args]
    print(f"run {' '.join(command)}", flush=True)
    subprocess.run(command, check=True)


def main() -> None:
    args = parse_args()
    source_root = Path(args.source_root).expanduser().resolve()
    output_root = Path(args.output_root).expanduser().resolve()
    token = args.hf_token or ""

    archives = download_from_hf(args.source_repo_id, HF_SOURCE_FILES, source_root, token)
    librispeech_root = source_root / "LibriSpeech"
    train100_root = librispeech_root / "train-clean-100"
    train360_root = librispeech_root / "train-clean-360"
    if not train100_root.exists() or not train360_root.exists():
        extract_tarballs(archives, source_root)

    build_args = [
        "scripts/build_stage1_dataset.py",
        "--input-root",
        str(train100_root),
        "--input-root",
        str(train360_root),
        "--output-root",
        str(output_root),
        "--codec",
        args.codec,
        "--text-tokenizer",
        args.text_tokenizer,
        "--val-ratio",
        str(args.val_ratio),
        "--num-workers",
        str(args.num_workers),
    ]
    if args.limit > 0:
        build_args.extend(["--limit", str(args.limit)])
    run_python_script(build_args)

    if args.skip_upload or not args.target_repo_id:
        print(
            f"stage1_real_dataset_ready output_root={output_root} uploaded=no source_repo={args.source_repo_id}",
            flush=True,
        )
        return

    upload_args = [
        "scripts/upload_stage1_dataset_to_hf.py",
        "--repo-id",
        args.target_repo_id,
        "--dataset-root",
        str(output_root),
    ]
    if token:
        upload_args.extend(["--token", token])
    run_python_script(upload_args)
    print(
        f"stage1_real_dataset_ready output_root={output_root} uploaded=yes target_repo={args.target_repo_id}",
        flush=True,
    )


if __name__ == "__main__":
    main()
