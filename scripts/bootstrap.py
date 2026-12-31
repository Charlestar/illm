from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import tomllib
import uuid
import venv
from pathlib import Path
from typing import Any, NoReturn, Sequence, cast

from _toolchain_common import (
    PROFILE_PATTERN,
    SCHEMA_VERSION,
    ToolchainFailure,
    assert_c_only_path,
    atomic_write_json,
    atomic_write_text,
    bootstrap_digest,
    environment_entrypoint,
    environment_python,
    environment_site_packages,
    expected_package_versions,
    installed_packages_probe_code,
    is_within,
    lock_digest,
    manifest_digest,
    normalized_path,
    project_digest,
)
from _runtime_artifacts import (
    artifact_identities,
    artifact_path,
    isolated_environment,
    load_runtime_lock,
    runtime_probe,
    verify_runtime_cache,
    verify_runtime_host,
)


class ToolchainArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        raise ToolchainFailure("INVALID_ARGUMENT", message)


def _parser() -> ToolchainArgumentParser:
    parser = ToolchainArgumentParser(description="Build an offline iLLM toolchain")
    parser.add_argument("--profile", required=True)
    parser.add_argument("--locked", action="store_true")
    parser.add_argument("--write-manifest", type=Path, required=True)
    parser.add_argument("--write-manifest-digest", type=Path)
    parser.add_argument("--runtime-profile", help="explicit v01-cpu/v01-cuda alias or runtime profile ID")
    parser.add_argument("--artifact-cache", type=Path)
    parser.add_argument("--reuse-env", action="store_true",
                        help="reuse an existing locked base venv via .pth files without unpacking runtime wheels")
    parser.add_argument("--reuse-venv", type=Path,
                        help="explicit base venv path to reuse on C: / native Linux storage (requires --reuse-env)")
    parser.add_argument("--offline", action="store_true", help="bootstrap always operates offline; explicit for tutorials")
    parser.add_argument("--require-new-environment", action="store_true",
                        help="atomically refuse an existing managed environment instead of replacing it")
    return parser


def _safe_remove_environment(environment_root: Path, environments_root: Path) -> None:
    resolved = environment_root.resolve()
    parent = environments_root.resolve()
    if resolved.parent != parent or not is_within(resolved, parent) or resolved == parent:
        raise ToolchainFailure(
            "TOOLCHAIN_MISMATCH",
            "refusing to remove an environment outside the managed root",
            environment_root=str(resolved),
        )
    if resolved.exists():
        shutil.rmtree(resolved)


def _run(command: list[str], *, cwd: Path) -> None:
    process = subprocess.run(command, cwd=cwd, text=True, env=isolated_environment())
    if process.returncode != 0:
        raise ToolchainFailure(
            "TOOLCHAIN_MISMATCH",
            "locked environment installation failed",
            command=command,
            returncode=process.returncode,
        )


def _install(
    project_root: Path, environment_root: Path,
    runtime_lock: dict[str, Any] | None = None, artifact_cache: Path | None = None,
) -> tuple[Path, Path, dict[str, str]]:
    builder = venv.EnvBuilder(with_pip=True, clear=False, symlinks=False)
    builder.create(environment_root)
    python = environment_python(environment_root).resolve()
    if not python.is_file():
        raise ToolchainFailure("TOOLCHAIN_MISMATCH", "venv did not create an interpreter")
    wheelhouse = project_root / "vendor" / "wheels"
    bootstrap_lock = project_root / "requirements-bootstrap.lock"
    development_lock = project_root / "requirements-dev.lock"
    _run(
        [
            str(python),
            "-m",
            "pip",
            "install",
            "--disable-pip-version-check",
            "--no-compile",
            "--no-index",
            "--find-links",
            str(wheelhouse),
            "--require-hashes",
            "-r",
            str(bootstrap_lock),
        ],
        cwd=project_root,
    )
    _run(
        [
            str(python),
            "-m",
            "pip",
            "install",
            "--disable-pip-version-check",
            "--no-compile",
            "--no-index",
            "--find-links",
            str(wheelhouse),
            "--require-hashes",
            "-r",
            str(development_lock),
        ],
        cwd=project_root,
    )
    if runtime_lock is not None:
        if artifact_cache is None:
            raise ToolchainFailure("TOOLCHAIN_MISMATCH", "runtime artifact cache is required")
        runtime_requirements = environment_root / ".runtime-requirements.txt"
        atomic_write_text(runtime_requirements, "\n".join(
            f"{artifact['name']} @ {artifact_path(artifact_cache, artifact).as_uri()} --hash=sha256:{artifact['sha256']}"
            for artifact in runtime_lock["artifacts"]
        ) + "\n")
        _run([
            str(python), "-m", "pip", "install", "--disable-pip-version-check", "--no-compile", "--no-index",
            "--only-binary", ":all:", "--no-deps", "--require-hashes", "-r", str(runtime_requirements),
        ], cwd=project_root)
    _run(
        [
            str(python),
            "-m",
            "pip",
            "install",
            "--disable-pip-version-check",
            "--no-compile",
            "--no-index",
            "--no-build-isolation",
            "--no-deps",
            str(project_root),
        ],
        cwd=project_root,
    )
    entrypoint = environment_entrypoint(environment_root, "illm").resolve()
    if not entrypoint.is_file():
        raise ToolchainFailure("TOOLCHAIN_MISMATCH", "locked illm entrypoint is missing")
    package_probe = subprocess.run(
        [
            str(python),
            "-I",
            "-c",
            installed_packages_probe_code(),
        ],
        cwd=project_root,
        check=True,
        capture_output=True,
        text=True,
    )
    installed_packages = json.loads(package_probe.stdout)
    expected_packages = expected_package_versions(project_root, runtime_lock)
    if installed_packages != expected_packages:
        raise ToolchainFailure(
            "TOOLCHAIN_MISMATCH",
            "installed package set does not exactly match locked packages",
            expected=expected_packages,
            actual=installed_packages,
        )
    _run([str(python), "-m", "pip", "check", "--disable-pip-version-check"], cwd=project_root)
    return python, entrypoint, installed_packages


def _resolve_reuse_venv(reuse_venv: Path | None, runtime_lock: dict[str, Any] | None) -> Path:
    default_wsl_base = Path("/home/istar/illm-v01-release-gpu-s6j2Pk/.illm/envs/v01-release-gpu")
    candidate = reuse_venv
    if candidate is None:
        env_value = os.environ.get("ILLM_REUSE_VENV")
        if env_value:
            candidate = Path(env_value)
        elif (
            os.name != "nt"
            and runtime_lock is not None
            and runtime_lock.get("profile_id") == "py312-linux-x86_64-cu126"
            and default_wsl_base.is_dir()
        ):
            candidate = default_wsl_base
        else:
            raise ToolchainFailure("INVALID_ARGUMENT", "--reuse-env requires --reuse-venv")
    resolved = assert_c_only_path(candidate, label="reuse_venv")
    if (
        not resolved.is_dir()
        or not environment_python(resolved).is_file()
        or not environment_site_packages(resolved).is_dir()
    ):
        raise ToolchainFailure(
            "TOOLCHAIN_MISMATCH",
            "reused base venv is missing or incomplete",
            base_venv=str(resolved),
        )
    sentinel_path = resolved / ".illm-toolchain.json"
    if sentinel_path.is_file():
        try:
            sentinel = json.loads(sentinel_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ToolchainFailure("TOOLCHAIN_MISMATCH", "reused base venv sentinel is unreadable") from exc
        if not isinstance(sentinel, dict) or sentinel.get("state") != "ready":
            raise ToolchainFailure("TOOLCHAIN_MISMATCH", "reused base venv sentinel is not ready")
        if runtime_lock is not None and sentinel.get("runtime_profile_id") is not None:
            if (
                sentinel.get("runtime_profile_id") != runtime_lock["profile_id"]
                or sentinel.get("runtime_lock_digest") != runtime_lock["lock_digest"]
            ):
                raise ToolchainFailure("TOOLCHAIN_MISMATCH", "reused base venv runtime profile mismatch")
    return resolved


def _install_reused(
    project_root: Path,
    environment_root: Path,
    base_venv: Path,
    runtime_lock: dict[str, Any] | None = None,
    *,
    in_place: bool = False,
) -> tuple[Path, Path, dict[str, str]]:
    if not in_place:
        builder = venv.EnvBuilder(with_pip=False, clear=False, symlinks=False)
        builder.create(environment_root)
    python = environment_python(environment_root).resolve()
    if not python.is_file():
        raise ToolchainFailure("TOOLCHAIN_MISMATCH", "venv did not create an interpreter")
    site_packages = environment_site_packages(environment_root)
    if not site_packages.is_dir():
        raise ToolchainFailure("TOOLCHAIN_MISMATCH", "reused venv site-packages directory is missing")
    base_site_packages = environment_site_packages(base_venv).resolve()
    atomic_write_text(site_packages / "00_illm_src.pth", str((project_root / "src").resolve()) + "\n")
    if normalized_path(base_venv) != normalized_path(environment_root):
        atomic_write_text(site_packages / "10_reused_runtime.pth", str(base_site_packages) + "\n")
    project_meta = tomllib.loads((project_root / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    dist_name = str(project_meta["name"])
    dist_version = str(project_meta["version"])
    dist_info = site_packages / f"{dist_name}-{dist_version}.dist-info"
    dist_info.mkdir(parents=True, exist_ok=True)
    atomic_write_text(
        dist_info / "METADATA",
        f"Metadata-Version: 2.1\nName: {dist_name}\nVersion: {dist_version}\n",
    )
    atomic_write_text(dist_info / "INSTALLER", "illm-bootstrap\n")
    atomic_write_text(dist_info / "entry_points.txt", "[console_scripts]\nillm = illm.cli:main\n")
    atomic_write_text(dist_info / "RECORD", "")
    if os.name == "nt":
        launcher = environment_root / "Scripts" / "illm.cmd"
        atomic_write_text(launcher, f'@echo off\n"{python}" -m illm.cli %*\n')
    else:
        launcher = environment_root / "bin" / "illm"
        atomic_write_text(
            launcher,
            f"#!{python}\n"
            "import sys\n"
            "from illm.cli import main\n"
            "if __name__ == '__main__':\n"
            "    sys.argv[0] = sys.argv[0].removesuffix('.exe')\n"
            "    sys.exit(main())\n",
        )
        launcher.chmod(0o755)
    entrypoint = environment_entrypoint(environment_root, "illm").resolve()
    if not entrypoint.is_file():
        raise ToolchainFailure("TOOLCHAIN_MISMATCH", "locked illm entrypoint is missing")
    package_probe = subprocess.run(
        [
            str(python),
            "-I",
            "-c",
            installed_packages_probe_code(),
        ],
        cwd=project_root,
        check=True,
        capture_output=True,
        text=True,
    )
    installed_packages = cast(dict[str, str], json.loads(package_probe.stdout))
    expected_packages = expected_package_versions(project_root, runtime_lock)
    if installed_packages != expected_packages:
        raise ToolchainFailure(
            "TOOLCHAIN_MISMATCH",
            "installed package set does not exactly match locked packages",
            expected=expected_packages,
            actual=installed_packages,
        )
    return python, entrypoint, installed_packages


def bootstrap(argv: Sequence[str] | None = None) -> dict[str, object]:
    args = _parser().parse_args(argv)
    if not args.locked:
        raise ToolchainFailure("INVALID_ARGUMENT", "--locked is required for a finalized manifest")
    if not PROFILE_PATTERN.fullmatch(args.profile):
        raise ToolchainFailure("INVALID_ARGUMENT", "profile contains unsupported characters")
    if sys.version_info < (3, 11):
        raise ToolchainFailure(
            "TOOLCHAIN_MISMATCH",
            "Python 3.11 or newer is required",
            actual=platform.python_version(),
        )
    project_root = Path(__file__).resolve().parents[1]
    runtime_lock = load_runtime_lock(project_root, args.runtime_profile) if args.runtime_profile else None
    if args.reuse_env and args.require_new_environment:
        raise ToolchainFailure("INVALID_ARGUMENT", "--reuse-env and --require-new-environment are mutually exclusive")
    if args.reuse_venv is not None and not args.reuse_env:
        raise ToolchainFailure("INVALID_ARGUMENT", "--reuse-venv requires --reuse-env")
    if args.artifact_cache is not None and runtime_lock is None:
        raise ToolchainFailure("INVALID_ARGUMENT", "--artifact-cache requires --runtime-profile")
    if args.artifact_cache is not None:
        assert_c_only_path(args.artifact_cache, label="artifact_cache")
    manifest_path = args.write_manifest.resolve()
    if not is_within(manifest_path, project_root):
        raise ToolchainFailure("INVALID_ARGUMENT", "manifest must be written inside the project root")
    digest_path = args.write_manifest_digest.resolve() if args.write_manifest_digest else None
    if digest_path and not is_within(digest_path, project_root):
        raise ToolchainFailure("INVALID_ARGUMENT", "manifest digest must be inside project root")
    environments_root = (project_root / ".illm" / "envs").resolve()
    if args.require_new_environment and not environments_root.is_relative_to(project_root):
        raise ToolchainFailure("INVALID_ARGUMENT", "fresh environment root must remain inside the project")
    environments_root.mkdir(parents=True, exist_ok=True)
    environment_root = (environments_root / args.profile).resolve()

    reusable_in_place = False
    base_venv: Path | None = None
    if args.reuse_env:
        if (
            args.reuse_venv is None
            and not (environments_root / args.profile).is_symlink()
            and environment_root.parent == environments_root
            and environment_root.is_dir()
            and environment_python(environment_root).is_file()
            and environment_site_packages(environment_root).is_dir()
        ):
            in_place_sentinel_path = environment_root / ".illm-toolchain.json"
            in_place_base: Path | None = environment_root
            if in_place_sentinel_path.is_file():
                try:
                    loaded_sentinel = json.loads(in_place_sentinel_path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    loaded_sentinel = None
                if (
                    isinstance(loaded_sentinel, dict)
                    and loaded_sentinel.get("reuse_base_venv") is True
                    and isinstance(loaded_sentinel.get("base_venv"), str)
                ):
                    in_place_base = Path(loaded_sentinel["base_venv"])
            base_venv = _resolve_reuse_venv(in_place_base, runtime_lock)
            reusable_in_place = True
        else:
            base_venv = _resolve_reuse_venv(args.reuse_venv, runtime_lock)

    if args.artifact_cache is not None:
        artifact_cache = assert_c_only_path(args.artifact_cache, label="artifact_cache")
    elif base_venv is not None:
        artifact_cache = base_venv
    else:
        artifact_cache = assert_c_only_path(project_root / ".illm" / "cache" / "runtime", label="artifact_cache")

    if runtime_lock is not None:
        verify_runtime_host(runtime_lock)
        expected_package_versions(project_root, runtime_lock)
        if not args.reuse_env:
            verify_runtime_cache(runtime_lock, artifact_cache)
    if base_venv is not None and not reusable_in_place and (
        normalized_path(base_venv) == normalized_path(environment_root)
        or is_within(base_venv, environment_root)
        or is_within(environment_root, base_venv)
    ):
        raise ToolchainFailure("INVALID_ARGUMENT", "reused base venv cannot overlap target environment")
    if args.require_new_environment:
        if (environments_root / args.profile).is_symlink() or environment_root.parent != environments_root:
            raise ToolchainFailure("INVALID_ARGUMENT", "fresh environment cannot follow an escaped link")
        try:
            environment_root.mkdir(exist_ok=False)
        except FileExistsError as exc:
            raise ToolchainFailure("INVALID_ARGUMENT", "fresh environment already exists and will not be replaced") from exc
    elif not reusable_in_place:
        _safe_remove_environment(environment_root, environments_root)
        environment_root.mkdir(parents=True)
    atomic_write_json(environment_root / "INCOMPLETE", {"reason": "bootstrap_in_progress"})

    expected_lock_digest = lock_digest(project_root, runtime_lock)
    expected_bootstrap_digest = bootstrap_digest(project_root)
    expected_project_digest = project_digest(project_root)
    environment_id = str(uuid.uuid4())
    try:
        if base_venv is not None:
            python, entrypoint, installed_packages = _install_reused(
                project_root,
                environment_root,
                base_venv,
                runtime_lock,
                in_place=reusable_in_place,
            )
        else:
            python, entrypoint, installed_packages = _install(project_root, environment_root, runtime_lock, artifact_cache)
        probe = runtime_probe(python, runtime_lock) if runtime_lock else None
        sentinel: dict[str, Any] = {
            "schema_version": 1 if runtime_lock else SCHEMA_VERSION,
            "state": "ready",
            "environment_id": environment_id,
            "lock_digest": expected_lock_digest,
            "python_executable": str(python),
        }
        if runtime_lock:
            sentinel.update({"runtime_profile_id": runtime_lock["profile_id"], "runtime_lock_digest": runtime_lock["lock_digest"]})
        if base_venv is not None:
            sentinel.update({"reuse_base_venv": True, "base_venv": str(base_venv)})
        atomic_write_json(environment_root / ".illm-toolchain.json", sentinel)
        (environment_root / "INCOMPLETE").unlink(missing_ok=True)
        manifest: dict[str, object] = {
            "schema_version": 1 if runtime_lock else SCHEMA_VERSION,
            "finalized": True,
            "profile": args.profile,
            "os": platform.system(),
            "arch": platform.machine(),
            "python_version": platform.python_version(),
            "project_root": str(project_root),
            "environment_root": str(environment_root),
            "python_executable": str(python),
            "entrypoints": {"illm": str(entrypoint)},
            "installed_packages": installed_packages,
            "environment_id": environment_id,
            "bootstrap_digest": expected_bootstrap_digest,
            "lock_digest": expected_lock_digest,
            "project_root_digest": expected_project_digest,
        }
        if runtime_lock:
            manifest.update({
                "runtime_profile_id": runtime_lock["profile_id"],
                "runtime_lock_digest": runtime_lock["lock_digest"],
                "runtime_artifacts": artifact_identities(runtime_lock),
                "artifact_cache": str(artifact_cache), "runtime_probe": probe,
            })
        manifest["manifest_digest"] = manifest_digest(manifest)
        atomic_write_json(manifest_path, manifest)
        if digest_path:
            atomic_write_text(digest_path, str(manifest["manifest_digest"]) + "\n", encoding="ascii")
        return manifest
    except Exception as exc:
        manifest_path.unlink(missing_ok=True)
        (environment_root / ".illm-toolchain.json").unlink(missing_ok=True)
        atomic_write_json(
            environment_root / "INCOMPLETE",
            {"reason": "bootstrap_failed", "exception_type": type(exc).__name__},
        )
        raise


def main(argv: Sequence[str] | None = None) -> int:
    try:
        manifest = bootstrap(argv)
        print(json.dumps(manifest, ensure_ascii=False, sort_keys=True))
        return 0
    except ToolchainFailure as exc:
        print(json.dumps(exc.as_dict(), ensure_ascii=False, sort_keys=True), file=sys.stderr)
        return 64 if exc.code == "INVALID_ARGUMENT" else 70
    except Exception as exc:
        failure = ToolchainFailure(
            "TOOLCHAIN_MISMATCH",
            "bootstrap failed before manifest finalization",
            exception_type=type(exc).__name__,
            reason=str(exc),
        )
        print(json.dumps(failure.as_dict(), ensure_ascii=False, sort_keys=True), file=sys.stderr)
        return 70


if __name__ == "__main__":
    raise SystemExit(main())
