"""Build and smoke-test first-party wheels in isolated, source-free environments.

The tooling requires Python 3.11+. Run `list`, `build --wheel-dir DIR`, then
`check --wheel-dir DIR [--package DISTRIBUTION]`. Installations use only each
package's declared runtime dependencies; optional GPU/model execution is excluded.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import tomllib
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def packages():
    manifests = [ROOT / "pyproject.toml"]
    for directory in ("converters", "operators", "integrations"):
        manifests.extend((ROOT / directory).rglob("pyproject.toml"))
    result = []
    seen = set()
    for manifest in sorted(manifests):
        # Compatibility symlinks must not create duplicate distributions.
        manifest = manifest.resolve()
        if manifest in seen:
            continue
        seen.add(manifest)
        config = tomllib.loads(manifest.read_text())
        project = config["project"]
        source = manifest.parent
        modules = sorted(p.name for p in (source / "src").glob("*")
                         if p.is_dir() and (p / "__init__.py").is_file())
        modules.extend(config.get("tool", {}).get("setuptools", {}).get("py-modules", []))
        resources = []
        for module in modules:
            for path in (source / "src" / module).rglob("*"):
                if path.is_file() and path.suffix not in (".py", ".pyc") and "__pycache__" not in path.parts:
                    resources.append(str(path.relative_to(source / "src")))
        result.append(dict(path=str(source.relative_to(ROOT)) or ".", name=project["name"],
                           version=project["version"], modules=modules,
                           scripts=project.get("scripts", {}), resources=sorted(resources)))
    names = [p["name"] for p in result]
    if len(names) != len(set(names)):
        raise ValueError("duplicate first-party distribution names")
    return result


def run(command, **kwargs):
    print("+", *map(str, command), flush=True)
    subprocess.run(list(map(str, command)), check=True, timeout=300, **kwargs)


def check_checks_sources(wheel):
    """Reject stale build files as well as missing or changed package sources."""
    source = ROOT / "operators/checks/src"
    expected = {p.relative_to(source).as_posix(): p.read_bytes()
                for p in (source / "wmdata_checks").rglob("*")
                if p.is_file() and p.suffix in (".py", ".json", ".cu")}
    with zipfile.ZipFile(wheel) as archive:
        actual = {name: archive.read(name) for name in archive.namelist()
                  if name.startswith("wmdata_checks/")
                  and Path(name).suffix in (".py", ".json", ".cu")}
    extra = actual.keys() - expected.keys()
    missing = expected.keys() - actual.keys()
    changed = {name for name in actual.keys() & expected.keys()
               if actual[name] != expected[name]}
    if extra or missing or changed:
        raise ValueError(f"checks wheel differs from source: extra={sorted(extra)}, "
                         f"missing={sorted(missing)}, changed={sorted(changed)}")


def check(package, wheel_dir):
    filename = package["name"].replace("-", "_") + "-" + package["version"] + "-"
    wheels = list(wheel_dir.glob(filename + "*.whl"))
    if len(wheels) != 1:
        raise ValueError(f"expected one wheel for {package['name']}: {wheels}")
    if package["name"] == "wmdata-checks":
        check_checks_sources(wheels[0])
    with zipfile.ZipFile(wheels[0]) as archive:
        missing = set(package["resources"]) - set(archive.namelist())
        if missing:
            raise ValueError(f"missing packaged resources: {sorted(missing)}")
    with tempfile.TemporaryDirectory(prefix="wmdata-wheel-") as temporary:
        work = Path(temporary)
        env = dict(os.environ)
        env.pop("PYTHONPATH", None)
        env.pop("PYTHONHOME", None)
        python = work / "venv/bin/python"
        run([sys.executable, "-m", "venv", work / "venv"], cwd=work, env=env)
        # Pin every first-party dependency to this checkout's built wheel.
        constraints = work / "constraints.txt"
        references = []
        for item in packages():
            pattern = item["name"].replace("-", "_") + "-" + item["version"] + "-*.whl"
            candidates = list(wheel_dir.glob(pattern))
            if len(candidates) != 1:
                raise ValueError(f"expected one first-party wheel: {pattern}")
            references.append(f"{item['name']} @ {candidates[0].as_uri()}\n")
        constraints.write_text("".join(references))
        run([python, "-m", "pip", "install", "--find-links", wheel_dir,
             "--constraint", constraints, wheels[0]], cwd=work, env=env)
        run([python, "-m", "pip", "check"], cwd=work, env=env)
        probe = '''
import importlib, importlib.metadata, importlib.util, json, pathlib, sys
p = json.loads(sys.argv[1])
prefix = pathlib.Path(sys.prefix).resolve()
for name in p['modules']:
    module = importlib.import_module(name)
    assert pathlib.Path(module.__file__).resolve().is_relative_to(prefix), module.__file__
    primary = name == p['name'].replace('-', '_') or (
        p['name'] == 'evophys-wmdata-standard' and name == 'wmdata_standard')
    if primary and hasattr(module, '__version__'):
        assert module.__version__ == p['version'], (name, module.__version__, p['version'])
dist = importlib.metadata.distribution(p['name'])
for resource in p['resources']:
    assert dist.locate_file(resource).is_file(), resource
if p['name'] == 'evophys-wmdata-standard':
    import importlib.util
    from wmdata_standard.contracts import central_registry, central_registry_root, registered_schemas, storage_contract
    registry = central_registry_root()
    assert registry.resolve().is_relative_to(prefix), registry
    expected = json.loads(sys.argv[2])
    assert central_registry() == expected
    schemas = registered_schemas()['schemas']
    assert set(schemas) == {entry['schema_id'] for entry in expected['schemas']}
    for entry in expected['schemas']:
        assert json.loads((registry / entry['contract_path']).read_text()) == schemas[entry['schema_id']]
    for profile_id, contract in json.loads(sys.argv[3]).items():
        assert storage_contract(profile_id) == contract, profile_id
    assert importlib.util.find_spec('wmdata_standard.experimental_extensions') is None
if p['name'] == 'wmdata-checks':
    from importlib.resources import files
    from wmdata_checks.catalog import CHECKS
    from wmdata_checks.publication import code_identity
    from wmdata_checks.hand._shared.parameters import parameters
    resources = files('wmdata_checks')
    defaults = json.loads(resources.joinpath('hand/_shared/default.json').read_text())
    assert parameters({}) == parameters(defaults)
    assert len(CHECKS) == 15
    assert "motion_blur" not in CHECKS
    for spec in CHECKS.values():
        assert spec.contract()['label_fields'] == [spec.field]
    assert code_identity().startswith('sha256:')
    for old in ('wmdata-hand-gpu', 'wmdata-hand-quality', 'wmdata-hand-visibility',
                'wmdata-vision-quality', 'wmdata-rgb-exception'):
        try:
            importlib.metadata.distribution(old)
        except importlib.metadata.PackageNotFoundError:
            pass
        else:
            raise AssertionError('removed distribution installed: ' + old)
        assert importlib.util.find_spec(old.replace('-', '_')) is None, old
    assert 'cupy' not in sys.modules and 'PyNvVideoCodec' not in sys.modules
if p['name'] == 'wmdata-selection':
    from importlib.resources import files
    resources = files('wmdata_selection').joinpath('contracts')
    assert len([p for p in resources.iterdir() if p.name.endswith('.json')]) == 2
'''
        registry = (ROOT / "registry/index.json").read_text()
        contracts = ROOT / "src/wmdata_standard/contracts"
        profiles = json.loads((contracts / "storage-profiles.json").read_text())["profiles"]
        storage = {p["profile_id"]: json.loads((contracts / p["contract_path"]).read_text())
                   for p in profiles}
        run([python, "-I", "-c", probe, json.dumps(package), registry, json.dumps(storage)],
            cwd=work, env=env)
        for command in package["scripts"]:
            run([work / "venv/bin" / command, "--help"], cwd=work, env=env)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("list", "build", "check"))
    parser.add_argument("--wheel-dir", type=Path)
    parser.add_argument("--package")
    args = parser.parse_args()
    items = packages()
    if args.action == "list":
        print(json.dumps(items, indent=2))
        return
    if args.wheel_dir is None:
        parser.error("--wheel-dir is required")
    wheel_dir = args.wheel_dir.resolve()
    if args.package:
        items = [p for p in items if p["name"] == args.package]
        if not items:
            parser.error("unknown package")
    if args.action == "build":
        wheel_dir.mkdir(parents=True, exist_ok=True)
        for package in items:
            run([sys.executable, "-m", "pip", "wheel", "--no-deps", "--wheel-dir",
                 wheel_dir, ROOT / package["path"]])
    else:
        for package in items:
            check(package, wheel_dir)


if __name__ == "__main__":
    main()
