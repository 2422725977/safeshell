"""Fast 2-second Hugging Face README-only card updater using safe `.replace()` templating."""

from __future__ import annotations

import argparse
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
TEMPLATE_PATH = REPO_ROOT / "templates" / "HF_MODEL_CARD.md"


def render_model_card(
    *,
    model_name: str,
    base_model: str,
    hf_repo: str,
    github_url: str,
) -> str:
    """Render the HF Model Card using `.replace()` so JSON braces never break formatting."""
    text = TEMPLATE_PATH.read_text(encoding="utf-8")
    return (
        text.replace("__MODEL_NAME__", model_name)
        .replace("__BASE_MODEL__", base_model)
        .replace("__HF_REPO__", hf_repo)
        .replace("__GITHUB_URL__", github_url)
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Upload custom README.md cards to Hugging Face Hub.")
    parser.add_argument("--hf-user", required=True, help="Hugging Face username or organization.")
    parser.add_argument(
        "--github-url",
        default="https://github.com/2422725977/safeshell",
        help="GitHub repository URL.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Render cards locally without uploading.")
    args = parser.parse_args()

    gguf_repo = f"{args.hf_user}/SafeShell-3B-v4-GGUF"
    targets = [
        ("SafeShell-3B-v4", "unsloth/Qwen2.5-Coder-3B-Instruct", gguf_repo, False),
        ("SafeShell-3B-v4", "unsloth/Qwen2.5-Coder-3B-Instruct", f"{args.hf_user}/SafeShell-3B-v4-LoRA", True),
    ]

    api = None
    if not args.dry_run:
        from huggingface_hub import HfApi
        api = HfApi()

    for model_name, base_model, target_repo, is_lora in targets:
        card = render_model_card(
            model_name=model_name,
            base_model=base_model,
            hf_repo=gguf_repo,
            github_url=args.github_url,
        )
        if is_lora:
            card = card.replace("pipeline_tag: text-generation\n---", "library_name: peft\npipeline_tag: text-generation\n---", 1)
        if args.dry_run:
            suffix = "LoRA" if is_lora else "GGUF"
            out_path = REPO_ROOT / "outputs" / f"{model_name}_{suffix}_README.md"
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(card, encoding="utf-8")
            print(f"[DRY-RUN] Wrote {out_path}")
        else:
            assert api is not None
            api.upload_file(
                path_or_fileobj=card.encode("utf-8"),
                path_in_repo="README.md",
                repo_id=target_repo,
                repo_type="model",
                commit_message="Update benefit-first Model Card",
            )
            print(f"[UPLOADED] https://huggingface.co/{target_repo}")


if __name__ == "__main__":
    main()
