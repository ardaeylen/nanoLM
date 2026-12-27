import importlib
import pkgutil

import lmforge


def check_all_imports(package) -> list[tuple[str, Exception]]:
    """Import every module under `package` and return the ones that fail."""
    failures: list[tuple[str, Exception]] = []
    prefix = f"{package.__name__}."

    for module_info in pkgutil.walk_packages(
        path=package.__path__,
        prefix=prefix,
        onerror=lambda name: failures.append(
            (name, RuntimeError(f"Failed while scanning package {name}"))
        ),
    ):
        try:
            importlib.import_module(module_info.name)
        except Exception as exc:
            failures.append((module_info.name, exc))

    return failures


def test_every_module_imports():
    failures = check_all_imports(lmforge)
    assert not failures, "\n".join(f"{name}: {type(err).__name__}: {err}" for name, err in failures)


if __name__ == "__main__":
    errors = check_all_imports(lmforge)
    for mod_name, err in errors:
        print(f"FAIL {mod_name}: {type(err).__name__}: {err}")
    raise SystemExit(1 if errors else 0)
