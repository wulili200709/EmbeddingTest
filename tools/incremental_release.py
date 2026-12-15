"""Reuse a verified, local PyInstaller onedir build of the full LC System."""
from __future__ import annotations

import ast
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time

import PyInstaller
from PyInstaller.archive.readers import ZlibArchiveReader
from PyInstaller.archive.writers import ZlibArchiveWriter
from PyInstaller.building.api import PYZ
from PyInstaller.building.utils import format_binaries_and_datas
from PyInstaller.config import CONF


class CacheMiss(Exception):
    """The normal PyInstaller analysis needs to run again."""


def require(condition, reason):
    if not condition:
        raise CacheMiss(reason)


def stamp(path):
    info = os.stat(path)
    return [info.st_size, info.st_mtime_ns]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def checked_name(name):
    path = Path(name)
    require(path.parts and not path.anchor and ".." not in path.parts and ":" not in name,
            f"invalid destination {name!r}")
    return path


def is_product_data(name):
    parts = checked_name(name).parts
    return len(parts) > 1 and parts[0] == "EmbeddingTest" and parts[1] != "third_party"


def project_inputs(modules, packages, previous=None):
    """Only new external imports require PyInstaller to rediscover dependencies."""
    hashes, imports = {}, set()
    internal = set(packages).union(sys.builtin_module_names)
    for name, filename in modules.items():
        data = Path(filename).read_bytes()
        hashes[name] = hashlib.sha256(data).hexdigest()
        if previous and previous.get(name) == hashes[name]:
            continue
        for node in ast.walk(ast.parse(data, filename=str(filename))):
            if isinstance(node, ast.Import):
                imports.update(alias.name for alias in node.names if alias.name.split('.')[0] not in internal)
            elif isinstance(node, ast.ImportFrom) and not node.level and node.module.split('.')[0] not in internal:
                imports.update(f"{node.module}:{alias.name}" for alias in node.names)
            elif isinstance(node, ast.Call):
                func = getattr(node.func, "attr", getattr(node.func, "id", ""))
                if func in {"import_module", "__import__"}:
                    imports.add(ast.dump(node))
    return hashes, sorted(imports)


def package_sources(root, packages):
    files = {}
    for package in packages:
        for src in (root / package).rglob("*.py"):
            parts = src.relative_to(root).with_suffix("").parts
            name = ".".join(parts[:-1] if parts[-1] == "__init__" else parts)
            require(name not in files, f"ambiguous module {name}")
            files[name] = str(src)
    return files


class ReusedPYZ(PYZ):
    """Let PyInstaller build the bootstrapping modules and write its normal archive format."""

    def __init__(self, pure, previous, changed):
        self.previous = previous
        self.changed = changed
        super().__init__(pure)

    def _check_guts(self, data, last_build):
        # Use content hashes, including for an edit that preserved its timestamp.
        return True

    def assemble(self):
        changed = self.changed
        if not changed:
            shutil.copyfile(self.previous, self.name)
            return
        archive = ZlibArchiveReader(str(self.previous), check_pymagic=True)
        compressed = memoryview(self.previous.read_bytes())

        class Writer(ZlibArchiveWriter):
            @classmethod
            def _write_entry(cls, fp, entry, code_dict):
                name, filename, _ = entry
                if name in changed:
                    code_dict[name] = compile(Path(filename).read_bytes(), filename, "exec", dont_inherit=True)
                    return super()._write_entry(fp, entry, code_dict)
                kind, start, size = archive.toc[name]
                offset = fp.tell()
                fp.write(compressed[start:start + size])
                return name, (kind, offset, size)

        Writer(self.name, self.toc)


def copy_release(output, files, previous=None):
    """Copy only planned files. Never share writable files between two releases."""
    require(not output.exists(), f"staging directory already exists: {output}")
    jobs = []
    seen = set()
    for name, source, old_stamp in files:
        dest = checked_name(name)
        require(dest not in seen, f"duplicate destination {name}")
        seen.add(dest)
        jobs.append((dest, source, old_stamp))

    with tempfile.TemporaryDirectory(prefix="lc-build-", dir=output.parent) as tmp:
        stage = Path(tmp)
        for folder in {dest.parent for dest in seen}:
            (stage / folder).mkdir(parents=True, exist_ok=True)

        def copy(job):
            dest, source, old_stamp = job
            if previous and old_stamp and not is_product_data(str(dest)):
                try:
                    old = previous / dest
                    if stamp(old) == old_stamp and not old.is_symlink():
                        shutil.copy2(old, stage / dest)
                        return 1
                except OSError:
                    pass  # Release moved, in use or absent: use the original input.
            shutil.copy2(source, stage / dest)
            return 0

        with ThreadPoolExecutor(max_workers=12) as pool:
            reused = sum(pool.map(copy, jobs))
        require(not output.exists(), f"staging directory already exists: {output}")
        stage.rename(output)
    print(f"Reused {reused} runtime files, copied {len(jobs) - reused} current inputs.", flush=True)
    return reused


class ReleaseCache:
    def __init__(self, root, work, packages, datas, binaries):
        self.started = time.time_ns()
        self.root = root
        self.packages = packages
        self.index = work / "release-cache.json"
        self.archive = work / "release-cache.pyz"
        self.manifest = Path(os.environ["LC_SYSTEM_BUILD_MANIFEST"])
        inputs = format_binaries_and_datas(datas, workingdir=str(root))
        self.data = {n: s for n, s in inputs if is_product_data(n)}
        fixed = [(n, s) for n, s in inputs if not is_product_data(n)]
        fixed.extend(format_binaries_and_datas(binaries, workingdir=str(root)))
        self.environment = {
            "python": [sys.executable, sys.version], "pyinstaller": PyInstaller.__version__,
            "spec": digest(root / "LC_System.spec"), "builder": digest(__file__),
            "requirements": digest(root / "requirements.txt"),
            "inputs": sorted([n, s] for n, s in fixed),
            "extensions": sorted(str(p) for name in packages for p in (root / name).rglob("*.pyd")),
            "distributions": sorted(str(p) for base in sys.path if base.endswith("site-packages")
                                    for p in Path(base).glob("*.dist-info")),
        }

    def sources(self, pure, previous=None):
        local = {n: s for n, s, _ in pure if s and Path(s).is_relative_to(self.root)}
        current = package_sources(self.root, self.packages)
        for name, src in local.items():
            if name.split('.')[0] in self.packages:
                require(current.get(name) == src, f"module removed or relocated: {name}")
            else:
                current[name] = src
        hashes, imports = project_inputs(dict(current, __main__=self.root / "Main.py"), self.packages, previous)
        return current, hashes, imports

    def load(self):
        self.state = state = json.loads(self.index.read_bytes())
        checksum = state.pop("checksum")
        require(self.checksum() == checksum, "invalid release cache index")
        require(state["environment"] == self.environment, "packaging inputs or Python environment changed")
        require(digest(self.archive) == state["sha256"], "invalid compiled module cache")
        for source, recorded in state["dependencies"].items():
            require(stamp(source) == recorded, f"dependency changed: {source}")
        pure = [tuple(row) for row in state["pure"]]
        current, hashes, imports = self.sources(pure, state["hashes"])
        added = set(imports) - set(state["imports"])
        require(not added, f"new external or dynamic imports: {sorted(added)[:5]}")
        require(not any(Path(n).suffix.lower() in {".dll", ".pyd", ".exe"} for n in self.data),
                "product data includes native code")
        names = {n for n, _, _ in pure}
        previous = ZlibArchiveReader(str(self.archive), check_pymagic=True)
        require(names == set(previous.toc), "compiled module inventory changed")
        for name, path in current.items():
            if name not in names:
                require(name.rpartition(".")[0] in names | current.keys(), f"new namespace package for {name}")
                pure.append((name, path, "PYMODULE"))
        changed = {n for n in current if hashes[n] != state["hashes"].get(n)}
        print(f"Reusing dependency analysis and {len(pure) - len(changed)} compiled modules. "
              f"Compiling {len(changed)} updated modules.", flush=True)
        self.hashes = hashes
        self.scripts = [tuple(row) for row in state["scripts"]]
        CONF["pathex"] = [str(self.root), str(self.root / "third_party/MvImport")]
        return ReusedPYZ(pure, self.archive, changed)

    def collect(self, exe, output):
        history = self.root / "releases/history.json"
        records = json.loads(history.read_bytes()) if history.is_file() else []
        previous = next((Path(r["release_folder"]) for r in records
                         if r.get("build_id") == self.state["build_id"] and r.get("product_name") == "LC System"), None)
        files = [(name, src, prior) for name, src, prior in self.state["runtime"]]
        files.extend((n, s, None) for n, s in self.data.items())
        files.append(("LC System.exe", exe.name, None))
        copy_release(output, files, previous)

    def capture(self, pyz, scripts, collection):
        """Record only a regular, uncompressed Windows onedir layout."""
        require(not CONF["upx_available"], "UPX requires standard collection")
        current, self.hashes, imports = self.sources(pyz.toc)
        require(current.keys() <= {n for n, _, _ in pyz.toc}, "some project sources are not in the archive")
        runtime = []
        for name, src, kind in collection:
            if kind == "EXECUTABLE":
                continue
            require(kind in {"DATA", "EXTENSION", "BINARY"}, f"unsupported file type: {kind}")
            if is_product_data(name):
                require(kind == "DATA" and self.data.get(name) == src, f"unexpected product input: {name}")
            else:
                runtime.append([name, src, None])
        local_sources = set(current.values()) | {str(self.root / "Main.py")}
        require(all(os.stat(p).st_mtime_ns <= self.started for p in local_sources),
                "project code was edited during dependency analysis")
        dependencies = {src: stamp(src) for _, src, _ in [*pyz.toc, *scripts]
                        if src not in (None, "-") and src not in local_sources}
        # Some camera SDK modules are shipped both as bytecode and as standalone sources.
        dependencies.update({src: stamp(src) for _, src, _ in runtime})
        self.state = {"environment": self.environment, "scripts": scripts, "imports": imports,
                      "runtime": runtime, "dependencies": dependencies}

    def checksum(self):
        return hashlib.sha256(json.dumps(self.state, ensure_ascii=False).encode("utf-8")).hexdigest()

    def save(self, pyz, output):
        state = self.state
        for row in state["runtime"]:
            row[2] = stamp(output / row[0])
        state.update(pure=pyz.toc, hashes=self.hashes, sha256=digest(pyz.name),
                     build_id=json.loads(self.manifest.read_bytes())["build_id"])
        state["checksum"] = self.checksum()
        tmp = self.archive.with_suffix(".pyz.tmp")
        shutil.copyfile(pyz.name, tmp)
        tmp.replace(self.archive)
        tmp = self.index.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.index)
        print(f"Saved release cache: {self.index}", flush=True)
