"""Validate Module C lab records before resuming or accepting a run request."""
import argparse
import json
from pathlib import Path

from colab_c import SUITES, plan, require, signature, validate


def check(root, commit, gpu, smoke=False, partial=False):
    expected = {path: cfg for suite in SUITES for path, cfg in plan(suite, smoke)}
    present = {p.relative_to(root) for suite in SUITES
               for p in (root / suite).glob("*/*") if p.is_dir()}
    require(not present.difference(expected), f"Unexpected runs: {present.difference(expected)}")
    cohort, host, questions = None, None, {}
    for path, config in expected.items():
        folder = root / path
        if partial and path not in present:
            continue
        require(not (folder / ".lock").exists(), f"Active or interrupted run: {folder}")
        require((folder / "config.json").is_file(), f"Missing or incomplete run: {folder}")
        env = json.loads((folder / "config.json").read_text())["env"]
        if cohort is None:
            cohort = signature(dict(env, source_commit=commit))
            host = env["hostname"]
            print(host, gpu, cohort)
        require(env["gpu_name"] == "NVIDIA A100-SXM4-80GB" and env["gpu_index"] == gpu
                and env["hostname"] == host, f"Lab GPU mismatch in {folder}")
        validate(folder, config, cohort, questions, lab=True)
    print(f"Validated {len(present)}/{len(expected)} run directories")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--partial", action="store_true",
                        help="Allow absent directories before --skip-existing, never incomplete ones")
    args = parser.parse_args()
    check(args.root, args.commit, args.gpu, args.smoke, args.partial)
