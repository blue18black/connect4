"""solver.cpp を g++ でビルドして c4solver.dll を作る。

使い方: python -m connect4.solver.build   （solver.cpp が新しければ import 時にも自動で実行される）
g++ は PATH か、MSYS2 の標準の場所（C:/msys64/ucrt64/bin など）から探す。
依存 DLL を持ち歩かずに済むよう、libstdc++ / libgcc は静的リンクする。
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "solver.cpp")
LIB = os.path.join(HERE, "c4solver.dll" if os.name == "nt" else "libc4solver.so")
_MSYS_DIRS = [r"C:\msys64\ucrt64\bin", r"C:\msys64\mingw64\bin", r"C:\msys64\clang64\bin"]


def find_compiler() -> str:
    exe = shutil.which("g++") or shutil.which("clang++")
    if exe:
        return exe
    for d in _MSYS_DIRS:
        p = os.path.join(d, "g++.exe")
        if os.path.exists(p):
            return p
    raise RuntimeError("C++ コンパイラ (g++) が見つかりません。MSYS2 の g++ を入れるか PATH を通してください。")


def needs_build() -> bool:
    return not os.path.exists(LIB) or os.path.getmtime(LIB) < os.path.getmtime(SRC)


def build(verbose: bool = True) -> str:
    cxx = find_compiler()
    cmd = [cxx, "-O3", "-march=native", "-std=c++17", "-shared", "-o", LIB, SRC]
    if os.name == "nt":
        cmd[1:1] = ["-static", "-static-libgcc", "-static-libstdc++"]
    else:
        cmd.insert(1, "-fPIC")
    env = dict(os.environ)
    env["PATH"] = os.path.dirname(cxx) + os.pathsep + env.get("PATH", "")  # cc1plus などの補助プログラム用
    if verbose:
        print("ビルド:", " ".join(cmd), file=sys.stderr)
    subprocess.run(cmd, check=True, env=env)
    return LIB


if __name__ == "__main__":
    build()
