import json
import os
from pathlib import Path
import runpy
import shutil
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from PyInstaller.archive.readers import ZlibArchiveReader
from PyInstaller.archive.writers import ZlibArchiveWriter
from PyInstaller.building.utils import format_binaries_and_datas
from PyInstaller.config import CONF

from tools.incremental_release import CacheMiss, ReleaseCache, copy_release, stamp


class DefaultProductTests(unittest.TestCase):
    def test_full_and_incremental_builds_use_only_the_clean_default(self):
        source = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "project"
            template = Path("tools/templates/default_session")
            shutil.copytree(source / template, root / template)
            shutil.copyfile(source / "LC_System.spec", root / "LC_System.spec")
            (root / "requirements.txt").touch()
            (root / "releases/notes").mkdir(parents=True)
            metadata = root / "artifacts/build/metadata/full"
            metadata.mkdir(parents=True)
            (metadata / "audit.db").touch()
            for name in ("products.json", "Default/session.json", "Default/test.jpg", "Customer/model.npz",
                         "model_library/weights", "_deleted/old.json", "products.json.bak"):
                path = root / ".qr_session" / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("private")
            (root / template / "Default/backup.bak").touch()
            sdk = root / "camera-sdk"
            sdk.mkdir()
            analysis = Mock()
            spec = root / "LC_System.spec"
            env = {"LC_SYSTEM_BUILD_MANIFEST": "", "HIK_MVS_RUNTIME_DIR": str(sdk)}
            with patch.dict(os.environ, env), patch.object(sys, "argv", [str(spec)]), \
                    patch("PyInstaller.utils.hooks.collect_submodules", return_value=[]), \
                    patch("PyInstaller.utils.hooks.collect_all", return_value=([], [], [])):
                runpy.run_path(str(spec), init_globals={
                    "SPECPATH": str(root), "DISTPATH": directory,
                    "Analysis": analysis, "PYZ": Mock(), "EXE": Mock(), "COLLECT": Mock(),
                })
                datas = analysis.call_args.kwargs["datas"]
                full = dict(format_binaries_and_datas(datas, workingdir=str(root)))
                cached = ReleaseCache(root, metadata, (), datas, []).data
            base = Path("EmbeddingTest/.qr_session")
            for files in (full, cached):
                products = {Path(n).relative_to(base).as_posix(): Path(s) for n, s in files.items()
                            if Path(n).is_relative_to(base)}
                self.assertEqual(set(products), {"products.json", "Default/inspection_items.json", "Default/session.json"})
                self.assertEqual(json.loads(products["products.json"].read_bytes()),
                                 {"products": ["Default"], "current_product": "Default"})
                self.assertEqual(json.loads(products["Default/inspection_items.json"].read_bytes()), [])
                session = json.loads(products["Default/session.json"].read_bytes())
                for field in ("train_files", "test_files", "ok_files", "ng_files", "ref_image", "runtime_camera_serials"):
                    self.assertFalse(session[field])


class IncrementalReleaseTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.temp = Path(directory.name)
        self.root = self.temp / "project"
        self.work = self.temp / "work"
        self.work.mkdir()
        (self.root / "app").mkdir(parents=True)
        self.manifest = self.root / "manifest.json"
        self.manifest.write_text('{"build_id":"ID"}')
        env = patch.dict(os.environ, LC_SYSTEM_BUILD_MANIFEST=str(self.manifest))
        env.start()
        self.addCleanup(env.stop)
        config = patch.dict(CONF, workpath=str(self.work), code_cache={}, upx_available=False)
        config.start()
        self.addCleanup(config.stop)
        for name in ("LC_System.spec", "Main.py", "requirements.txt", "app/__init__.py"):
            (self.root / name).write_text("")
        self.src = self.root / "app/main.py"
        self.src.write_text("import json\nvalue = 1\n")
        self.dependency = self.temp / "library.py"
        self.dependency.write_text("v = 42")
        archive = self.temp / "initial.pyz"
        toc = [("app", str(self.root / "app/__init__.py"), "PYMODULE"),
               ("app.main", str(self.src), "PYMODULE"), ("library", str(self.dependency), "PYMODULE")]
        ZlibArchiveWriter(str(archive), toc, {n: compile(Path(p).read_bytes(), p, "exec") for n, p, _ in toc})
        pyz = SimpleNamespace(name=archive, toc=toc)
        cache = self.cache()
        cache.capture(pyz, [("Main", str(self.root / "Main.py"), "PYSOURCE")], [])
        cache.save(pyz, self.temp)

    def cache(self):
        return ReleaseCache(self.root, self.work, ("app",), [], [])

    def test_unchanged_archive_is_reused_byte_for_byte(self):
        pyz = self.cache().load()
        self.assertEqual(Path(pyz.name).read_bytes(), (self.temp / "initial.pyz").read_bytes())

    def test_same_timestamp_edit_and_new_module_are_compiled(self):
        before = self.src.stat()
        self.src.write_text("import json\nvalue = 2\n")
        os.utime(self.src, ns=(before.st_atime_ns, before.st_mtime_ns))
        (self.root / "app/new.py").write_text("from time import monotonic\nfrom app.main import value\n")
        pyz = self.cache().load()
        self.assertEqual(pyz.changed, {"app.main", "app.new"})
        updated = ZlibArchiveReader(pyz.name)
        self.assertIn("app.new", updated.toc)
        self.assertIn(2, updated.extract("app.main").co_consts)
        self.assertIn(42, updated.extract("library").co_consts)

    def test_new_dependency_and_removed_module_require_reanalysis(self):
        self.src.write_text("import new_external_package")
        with self.assertRaisesRegex(CacheMiss, "new external"):
            self.cache().load()
        self.src.unlink()
        with self.assertRaisesRegex(CacheMiss, "removed"):
            self.cache().load()

    def test_environment_dependency_and_corrupt_cache_are_rejected(self):
        req = self.root / "requirements.txt"
        req.write_text("new_requirement")
        with self.assertRaisesRegex(CacheMiss, "environment"):
            self.cache().load()
        req.write_text("")
        self.dependency.write_text("v = 12345")
        with self.assertRaisesRegex(CacheMiss, "dependency changed"):
            self.cache().load()
        cache = self.cache()
        cache.archive.write_bytes(b"invalid")
        with self.assertRaisesRegex(CacheMiss, "compiled module"):
            cache.load()
        state = json.loads(cache.index.read_bytes())
        state["runtime"] = [["bad", "bad", None]]
        cache.index.write_text(json.dumps(state))
        with self.assertRaisesRegex(CacheMiss, "cache index"):
            self.cache().load()

    def test_copy_is_independent_and_rejects_stale_files(self):
        old, output = self.temp / "previous", self.temp / "new"
        files = []
        for name in ("lib.dll", "missing.dll", "edited.dll", "EmbeddingTest/config/app.json",
                     "EmbeddingTest/.qr_session/model", "EmbeddingTest/records/audit.db"):
            source = self.root / name
            source.parent.mkdir(exist_ok=True, parents=True)
            source.write_bytes(b"fresh")
            previous = old / name
            previous.parent.mkdir(exist_ok=True, parents=True)
            previous.write_bytes(b"fresh" if name.endswith(".dll") else b"used")
            files.append((name, source, stamp(previous)))
        (old / "missing.dll").unlink()
        (old / "edited.dll").write_bytes(b"edited")
        (old / "runtime.log").write_bytes(b"local")
        self.assertEqual(copy_release(output, files, old), 1)
        self.assertFalse((output / "runtime.log").exists())
        for name, source, _ in files:
            self.assertEqual((output / name).read_bytes(), b"fresh")
            self.assertFalse(os.path.samefile(output / name, source))
        (output / "lib.dll").write_bytes(b"new version")
        self.assertEqual((old / "lib.dll").read_bytes(), b"fresh")

    def test_bad_destination_or_failed_copy_never_publishes(self):
        output = self.temp / "out"
        for path in ("../escape", str(self.temp / "absolute")):
            with self.assertRaises(CacheMiss):
                copy_release(output, [(path, self.src, None)])
        with self.assertRaises(FileNotFoundError):
            copy_release(output, [("missing", self.temp / "missing", None)])
        self.assertFalse(output.exists())
        self.assertFalse(list(self.temp.glob("lc-build-*")))
