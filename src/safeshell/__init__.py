"""SafeShell: Hallucination-resistant, ShellCheck-verified Bash & DevOps copilot SLM."""

from safeshell.config import RunDirs, get_run_dirs, load_config
from safeshell.schema import SafeShellOutput, parse_model_output, strip_think_tags

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "RunDirs",
    "SafeShellOutput",
    "get_run_dirs",
    "load_config",
    "parse_model_output",
    "strip_think_tags",
]
