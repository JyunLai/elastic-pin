import os
import shutil
import subprocess
from pathlib import Path
from setuptools import Extension, find_packages, setup
from setuptools.command.build_ext import build_ext


class CMakeSharedLibBuildExt(build_ext):
    def build_extension(self, ext):
        root = Path(__file__).resolve().parent
        build_temp = Path(self.build_temp).resolve() / "cmake_elasticpin"
        build_temp.mkdir(parents=True, exist_ok=True)

        cmake_args = [
            "cmake",
            "-S", str(root),
            "-B", str(build_temp),
            "-DCMAKE_BUILD_TYPE=Release",
            "-DELASTICPIN_BUILD_TESTS=OFF",
            "-DELASTICPIN_BUILD_BENCHMARKS=OFF",
            "-DELASTICPIN_BUILD_DEMOS=OFF",
        ]
        if shutil.which("ninja"):
            cmake_args += ["-G", "Ninja"]

        subprocess.check_call(cmake_args)
        subprocess.check_call([
            "cmake", "--build", str(build_temp),
            "--target", "elasticpin_shared",
            "--parallel",
        ])

        built_so = build_temp / "libelasticpin.so"
        if not built_so.exists():
            raise RuntimeError(f"Expected built library at {built_so}, but not found.")

        # Copy into the wheel/build lib tree AND local source tree (for editable installs)
        ext_fullpath = Path(self.get_ext_fullpath(ext.name)).resolve()
        dest_dir = ext_fullpath.parent / "_lib"
        dest_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(built_so, dest_dir / "libelasticpin.so")

        if self.inplace:
            src_lib_dir = root / "python" / "elastic_pin" / "_lib"
            src_lib_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(built_so, src_lib_dir / "libelasticpin.so")

        # Keep setuptools happy with the dummy extension output path
        shutil.copy2(built_so, ext_fullpath)


setup(
    package_dir={"": "python"},
    packages=find_packages(where="python"),
    ext_modules=[Extension("elastic_pin._elasticpin_stub", sources=[])],
    cmdclass={"build_ext": CMakeSharedLibBuildExt},
    include_package_data=True,
    package_data={"elastic_pin": ["_lib/*.so"]},
)
