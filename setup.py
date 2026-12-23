"""Build the local-file reader using NumPy, libdeflate and zlib."""
from pathlib import Path

import numpy as np
from setuptools import Extension, setup

vendor = Path("vendor/pyBigWig")
lib = vendor / "libBigWig"
numpy = Path(np.get_include())
setup(
    ext_modules=[
        Extension(
            "turbowig._native",
            sources=[str(vendor / "pyBigWig.c"), *sorted(map(str, lib.glob("*.c")))],
            depends=[str(vendor / "pyBigWig.h"), *sorted(map(str, lib.glob("*.h")))],
            include_dirs=[str(lib), str(numpy)],
            library_dirs=[str(numpy.parent / "lib")],
            libraries=["deflate", "z", "npymath", "m"],
            define_macros=[
                ("NOCURL", "1"),
                ("WITHNUMPY", "1"),
                ("NPY_NO_DEPRECATED_API", "NPY_1_7_API_VERSION"),
            ],
            extra_compile_args=["-fvisibility=hidden"],
        )
    ]
)
