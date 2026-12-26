"""Audit one published source at a time. Source files stay in the ignored cache."""

import argparse
import json
import math
import re
from pathlib import Path, PurePosixPath

from measure import environment, require, save
from sources import DATA, ROOT, checked_file

MANIFEST = json.loads((ROOT / "external_sources.json").read_text())


def materialize(key, *, download=False):
    pin = MANIFEST[key]
    require(re.fullmatch(r"[a-zA-Z0-9_-]+/[a-zA-Z0-9_-]+", pin["repo"]))
    require(re.fullmatch(r"[0-9a-f]{40}", pin["revision"]))
    url = f"https://raw.githubusercontent.com/{pin['repo']}/{pin['revision']}/"
    local = DATA / "external" / key
    seen = set()
    for filename, n, sha in pin["files"]:
        relative = PurePosixPath(filename)
        require(
            re.fullmatch(r"[a-zA-Z0-9_./-]+", filename)
            and not relative.is_absolute()
            and ".." not in relative.parts
            and relative.suffix in {".json", ".csv", ".yaml", ".npz", ".pth", ".txt"}
            and relative not in seen
            and 0 < n <= 7_000_000
        )
        seen.add(relative)
        checked_file(local / relative, url + filename, n, sha, download=download)
    print(f"{key} verified {len(seen)} source hashes and lengths")
    return local


def compare(actual, reference, path="result"):
    """Exact categories and counts. Permit only small numerical drift."""
    require(type(actual) is type(reference), path)
    if isinstance(reference, dict):
        require(actual.keys() == reference.keys(), path)
        for name, expected in reference.items():
            compare(actual[name], expected, f"{path}.{name}")
    elif isinstance(reference, list):
        for i, (a, b) in enumerate(zip(actual, reference, strict=True)):
            compare(a, b, f"{path}[{i}]")
    elif isinstance(reference, float):
        tolerance = 1e-4 if path.endswith("max_abs_q_diff") else 1e-12
        require(math.isclose(actual, reference, abs_tol=tolerance, rel_tol=0), path)
    else:
        require(actual == reference, path)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("pilot", choices=tuple(MANIFEST))
    cli.add_argument(
        "--download", action="store_true", help="Fetch missing verified files"
    )
    cli.add_argument("--fetch-only", action="store_true")
    cli.add_argument(
        "--check", action="store_true", help="Compare with the published aggregates"
    )
    cli.add_argument(
        "--annotations", type=Path, help="Optional local FIFA annotations in TSV format"
    )
    cli.add_argument(
        "--view-sample",
        action="store_true",
        help="Show the method-masked FIFA documents locally",
    )
    args = cli.parse_args()
    if (args.annotations or args.view_sample) and args.pilot != "fifa":
        cli.error("Annotations are only supported for FIFA")
    if args.fetch_only and (args.check or args.annotations or args.view_sample):
        cli.error("Run the replay to check results or score annotations")
    source = materialize(args.pilot, download=args.download)
    if args.fetch_only:
        return
    env = environment()
    if args.pilot == "fifa":
        import external_fifa

        result = external_fifa.run(source, args.annotations, args.view_sample)
    elif args.pilot == "ttm":
        import external_ttm

        result = external_ttm.run(source)
    else:
        import external_fax

        result = external_fax.run(
            source, [name for name, _, _ in MANIFEST["fax"]["files"]]
        )
    name = "external_" + args.pilot
    result = {
        "revision": MANIFEST[args.pilot]["revision"],
        "environment": env,
        "aggregate": result,
    }
    save(name, result)
    if args.check:
        reference = json.loads((ROOT / "results" / (name + ".json")).read_text())
        recorded = json.loads(json.dumps(result, allow_nan=False))
        for field in ("revision", "aggregate"):
            compare(recorded[field], reference[field], field)
        print(f"{args.pilot} matches the reference aggregates")


if __name__ == "__main__":
    main()
