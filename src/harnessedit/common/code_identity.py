"""Content identities for execution and policy; independent of deployment paths."""
from functools import lru_cache
from hashlib import sha256
from pathlib import Path


def _code_identity(folders, files):
    root = Path(__file__).resolve().parents[1]
    paths = [root / name for name in files]
    for folder in folders:
        paths.extend(path for path in (root / folder).rglob("*") if path.suffix in {".py", ".md"})
    content = sha256()
    for path in sorted(set(paths)):
        content.update(str(path.relative_to(root)).encode() + b"\0" + path.read_bytes())
    return content.hexdigest()


@lru_cache(maxsize=1)
def implementation_identity() -> str:
    """Execution contract stored with observations; a policy edit does not invalidate images."""
    return _code_identity(("profile", "primitives", "workflows", "knowledge", "runtime", "backends"),
                          ("schemas.py", "requirements.py", "timing.py", "router/workflow_plan.py", "common/identity.py", "common/samples.py"))


@lru_cache(maxsize=1)
def policy_identity() -> str:
    return _code_identity(("router", "memory"), ())


@lru_cache(maxsize=1)
def execution_policy_identity() -> str:
    """Keep editing/selection changes, excluding offline distillation machinery."""
    return _code_identity(("router",), tuple("memory/" + name for name in (
        "context.py", "retrieval.py", "preference.py", "similarity.py", "applicability.py",
        "knowledge.py", "readonly.py", "trajectory_store.py", "categories.py")))


@lru_cache(maxsize=1)
def package_identity() -> str:
    """Bind a new study directory to the complete installed implementation."""
    return _code_identity((".",), ())


@lru_cache(maxsize=3)
def generator_implementation(provider):
    root = Path(__file__).resolve().parents[1] / "serving"
    name = {"qwen_image_edit": "qwen", "flux2_klein": "flux", "bagel": "bagel"}[provider]
    files = [root / "image_edit.py", root / "generator_adapters/common.py", root / f"generator_adapters/{name}.py"]
    return sha256(b"".join(path.read_bytes() for path in files)).hexdigest()
