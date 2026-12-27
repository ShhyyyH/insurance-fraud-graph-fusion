"""Rebuild local index files from data obtained by the user. No model fitting."""
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "research"))
import provider_development_cv as cv
import provider_fusion_attribution as fusion
from prepare_provider_data import digest, write_json


def rebuild():
    protocol = ROOT / "research/protocols/provider_fusion_attribution_v1.json"
    if digest(protocol) != fusion.APPROVED_SHA:
        raise ValueError("融合协议指纹不一致")
    cfg = json.loads(protocol.read_text(encoding="utf-8"))
    cv_cfg, base, _ = cv.load_context(ROOT / cfg["cv_protocol"], ROOT)
    _, _, labels, dev, test, _ = cv.load_development(ROOT, cv_cfg, base)
    plan = cv.make_plan(dev, labels, test, seed=cv_cfg["split_seed"])
    manifest = json.loads((ROOT / "reference/cv_manifest_template.json").read_text(encoding="utf-8"))
    manifest["sealed_original_test_ids"] = sorted(test)
    folder = (ROOT / cfg["reference_plan"]).parent
    folder.mkdir(parents=True, exist_ok=True)
    # Keep the original protocol and restore its two design files byte for byte.
    for key in ("design_json", "design_markdown"):
        target = ROOT / cfg[key]
        source = ROOT / "reference/design" / target.name
        expected = cfg["references_sha256"][cfg[key]]
        if digest(source) != expected:
            raise ValueError(f"设计文件与原协议不一致 {source}")
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            if digest(target) != expected:
                raise FileExistsError(f"本地已有另一版本 {target}")
        else:
            with target.open("xb") as stream:
                stream.write(source.read_bytes())
    with TemporaryDirectory(dir=folder) as work:
        pending = []
        for name, content in (("fold_plan.json", plan), ("run_manifest.json", manifest)):
            target = folder / name
            source = Path(work) / name
            write_json(source, content)
            expected = cfg["references_sha256"][target.relative_to(ROOT).as_posix()]
            if digest(source) != expected:
                raise ValueError("本次重建与原始划分不一致 " + name)
            if target.exists():
                if digest(target) != expected:
                    raise FileExistsError("本地已有另一版本 " + name)
            else:
                pending.append((source, target))
        for source, target in pending:
            source.rename(target)
    print("五折划分与清单已通过指纹校验。")


if __name__ == "__main__":
    rebuild()
