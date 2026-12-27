"""Check the frozen A–D configuration and fold membership without fitting models."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "research"))

import provider_development_cv as cv
import provider_fusion_attribution as fusion


def main():
    protocol = ROOT / "research/protocols/provider_fusion_attribution_v1.json"
    _, cv_config, baseline, _, original_plan, _ = fusion.load_context(protocol, ROOT)
    _, _, labels, development, held_out, _ = cv.load_development(ROOT, cv_config, baseline)
    if cv.make_plan(development, labels, held_out) != original_plan:
        raise ValueError("五折机构划分与原始记录不一致")
    print(f"输入核对通过。开发机构 {len(development)} 家，留出机构 {len(held_out)} 家，"
          f"共 {len(original_plan['folds'])} 折。")


if __name__ == "__main__":
    main()
