"""Download the source through the Kaggle CLI, or extract a local Kaggle ZIP."""
import argparse
import json
import shutil
import subprocess
import tempfile
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

from research.prepare_provider_data import digest

ROOT = Path(__file__).resolve().parent
PROTOCOL = ROOT / "research/protocols/provider_classification_v1.json"
DATASET = "rohitrox/healthcare-provider-fraud-detection-analysis"


def extract(archive, destination, expected):
    with ZipFile(archive) as source:
        members = [entry for entry in source.infolist()
                   if not entry.is_dir() and PurePosixPath(entry.filename).name in expected]
        names = [PurePosixPath(entry.filename).name for entry in members]
        if sorted(names) != sorted(expected):
            raise ValueError("压缩包中的四份 Train 文件缺失或重名")
        for entry, name in zip(members, names):
            target = destination / name
            with source.open(entry) as src, target.open("xb") as dst:
                shutil.copyfileobj(src, dst)
            if digest(target) != expected[name]:
                raise ValueError(f"原始数据指纹不一致：{name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="手动下载的 Kaggle ZIP")
    parser.add_argument("--destination", type=Path, default=ROOT / "data/raw")
    args = parser.parse_args()
    destination = args.destination.resolve()
    if destination.exists():
        parser.error(f"目标目录已存在：{destination}")
    if args.archive is None and shutil.which("kaggle") is None:
        parser.error("请先安装并按 Kaggle 要求配置 CLI，或传入 --archive。")
    expected = json.loads(PROTOCOL.read_text())["data"]["source_sha256"]
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        temp = Path(temp)
        archive = args.archive
        if archive is None:
            subprocess.run(["kaggle", "datasets", "download", "-d", DATASET, "-p", str(temp)], check=True)
            archive = temp / f"{DATASET.split('/')[-1]}.zip"
        staging = temp / "raw"
        staging.mkdir()
        extract(archive, staging, expected)
        staging.rename(destination)
    print(f"四份 Train 文件的 SHA-256 已核对：{destination}")


if __name__ == "__main__":
    main()
