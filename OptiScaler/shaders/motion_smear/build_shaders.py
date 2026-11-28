"""Builds the Motion Smear shaders.

Outputs into precompile/:
  MotionSmear_<Pass>_Shader.h  DXIL (cs_6_0) bytecode used by default
  MotionSmear_<Pass>_Src.h     HLSL source, compiled at runtime (cs_5_0) when precompiled shaders are disabled

Also compiles every pass with fxc cs_5_0 to make sure the runtime path builds.
Usage: python build_shaders.py
"""

import pathlib
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
TOOLS = HERE.parent / "shader_tools"
PRECOMPILE = HERE / "precompile"
PASSES = ["Prepare", "TileMax", "Apply"]


def run(cmd):
    print(" ".join(str(c) for c in cmd))
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(result.stdout)
        print(result.stderr)
        sys.exit(f"failed: {cmd[0]}")


def bytes_header(data: bytes, name: str) -> str:
    lines = []
    for i in range(0, len(data), 12):
        lines.append("    " + ", ".join(f"0x{b:02x}" for b in data[i : i + 12]))
    return f"#pragma once\n\ninline static const unsigned char {name}[] = {{\n" + ",\n".join(lines) + "\n};\n"


def source_header(source: str, name: str) -> str:
    # MSVC caps a single literal at ~16KB, split into adjacent raw literals
    chunks = [source[i : i + 8000] for i in range(0, len(source), 8000)]
    body = "\n".join(f'R"HLSL({c})HLSL"' for c in chunks)
    return f"#pragma once\n\n// Generated from MotionSmear_{name}.hlsl by build_shaders.py\ninline static const char MotionSmear_{name}_src[] =\n{body};\n"


def main():
    for name in PASSES:
        hlsl = PRECOMPILE / f"MotionSmear_{name}.hlsl"
        cso = PRECOMPILE / f"MotionSmear_{name}_Shader.cso"
        fxc_out = PRECOMPILE / f"MotionSmear_{name}_Shader_Dx11.cso"
        spv = PRECOMPILE / f"MotionSmear_{name}_Shader_Vk.spv"

        run([TOOLS / "dxc.exe", "-T", "cs_6_0", "-E", "CSMain", "-O3", "-Qstrip_debug", "-Qstrip_reflect", hlsl, "-Fo", cso])
        run([TOOLS / "fxc.exe", "/nologo", "/T", "cs_5_0", "/E", "CSMain", "/O3", hlsl, "/Fo", fxc_out])
        run([
            TOOLS / "dxc.exe", "-spirv", "-T", "cs_6_0", "-E", "CSMain", "-O3", "-Qstrip_debug",
            "-D", "VK_MODE", "-fspv-use-unknown-image-format",
            "-fvk-t-shift", "0", "0", "-fvk-u-shift", "5", "0",
            "-fvk-s-shift", "7", "0", "-fvk-b-shift", "9", "0",
            hlsl, "-Fo", spv,
        ])

        (PRECOMPILE / f"MotionSmear_{name}_Shader.h").write_text(
            bytes_header(cso.read_bytes(), f"MotionSmear_{name}_cso"), newline="\n"
        )
        (PRECOMPILE / f"MotionSmear_{name}_Shader_Vk.h").write_text(
            bytes_header(spv.read_bytes(), f"MotionSmear_{name}_spv"), newline="\n"
        )
        (PRECOMPILE / f"MotionSmear_{name}_Src.h").write_text(
            source_header(hlsl.read_text(), name), newline="\n"
        )
        fxc_out.unlink()

    print("done")


if __name__ == "__main__":
    main()
