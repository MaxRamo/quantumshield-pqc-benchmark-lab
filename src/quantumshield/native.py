
import importlib
import os
import platform
import shutil
import tempfile
from pathlib import Path
from types import ModuleType

_DLL_DIRECTORY_HANDLES: list[object] = []


def load_oqs() -> ModuleType:
    """Prepare and load the native liboqs library."""

    if platform.system() != "Windows":
        return importlib.import_module("oqs")

    dll_directory = Path(
        os.environ.get(
            "QUANTUMSHIELD_OQS_DLL_DIR",
            r"C:\msys64\ucrt64\bin",
        )
    )

    source_dll = dll_directory / "liboqs-9.dll"

    if not source_dll.is_file():
        raise RuntimeError(
            f"liboqs DLL not found: {source_dll}. "
            "Install liboqs or configure "
            "QUANTUMSHIELD_OQS_DLL_DIR."
        )

    install_directory = Path(
        os.environ.get(
            "OQS_INSTALL_PATH",
            str(Path(tempfile.gettempdir()) / "quantumshield-oqs"),
        )
    )

    target_directory = install_directory / "bin"
    target_dll = target_directory / "liboqs.dll"

    target_directory.mkdir(parents=True, exist_ok=True)

    if (
        not target_dll.exists()
        or source_dll.stat().st_mtime > target_dll.stat().st_mtime
    ):
        shutil.copy2(source_dll, target_dll)

    os.environ["OQS_INSTALL_PATH"] = str(install_directory)

    dll_handle = os.add_dll_directory(str(dll_directory))
    _DLL_DIRECTORY_HANDLES.append(dll_handle)

    return importlib.import_module("oqs")


oqs = load_oqs()
