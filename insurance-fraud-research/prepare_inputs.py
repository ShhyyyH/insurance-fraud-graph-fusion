"""Build the paper's inputs from the four original Kaggle CSV files."""
import argparse
import json
import tempfile
from pathlib import Path

from research.prepare_provider_data import digest, prepare, write_json

ROOT = Path(__file__).resolve().parent
PROTOCOL = ROOT / "research/protocols/provider_classification_v1.json"
REFERENCE = ROOT / "reference/prepared_manifest.json"
CONFIG = ROOT / "research/protocols/provider_own_features_baselines_v1.json"


def build_inputs(raw_dir):
    config = json.loads(CONFIG.read_text())
    destination = ROOT / config["prepared_data"]
    if destination.exists():
        raise FileExistsError(f"输入目录已存在。请用 check_inputs.py 核对：{destination}")
    if digest(REFERENCE) != config["prepared_manifest_sha256"]:
        raise ValueError("参考输入清单的指纹不匹配")
    expected = json.loads(REFERENCE.read_text())["output_sha256"]
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        pending = Path(temp) / "snapshot"
        generated = prepare(PROTOCOL, pending, raw_dir.resolve())
        observed = generated["output_sha256"]
        if observed != expected:
            mismatch = sorted(key for key in expected.keys() | observed.keys()
                              if expected.get(key) != observed.get(key))
            raise ValueError(f"重建输入与原实验快照不一致：{', '.join(mismatch)}")
        # Keep the actual build provenance and give the frozen readers the
        # portable reference inventory once every payload digest matches.
        provenance = dict(generated, source_sha256={
            Path(name).name: checksum for name, checksum in generated["source_sha256"].items()
        })
        write_json(pending / "preparation_provenance.json", provenance)
        (pending / "manifest.json").write_bytes(REFERENCE.read_bytes())
        status_path = pending / "run_status.json"
        status = json.loads(status_path.read_text())
        status["manifest_sha256"] = digest(REFERENCE)
        write_json(status_path, status)
        pending.rename(destination)
    print(f"全部输入指纹与参考快照一致。{destination}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path, help="包含 Kaggle 四份 Train CSV 的目录")
    build_inputs(parser.parse_args().data_dir)
