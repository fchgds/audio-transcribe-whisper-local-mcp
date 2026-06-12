from __future__ import annotations

import argparse
from pathlib import Path


def _validate_export_dependencies() -> None:
    try:
        import torch  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch is required only for model export. Install export dependencies with "
            '`pip install -e ".[export]"`.'
        ) from exc


def export_whisper_model(
    model: str,
    output: str,
    trust_remote_code: bool,
    attn_implementation: str | None,
) -> Path:
    _validate_export_dependencies()

    from optimum.exporters.openvino.convert import export_tokenizer
    from optimum.intel import OVModelForSpeechSeq2Seq
    from transformers import AutoConfig
    from transformers import AutoTokenizer

    output_dir = Path(output).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    config = AutoConfig.from_pretrained(model, trust_remote_code=trust_remote_code)
    if attn_implementation:
        config._attn_implementation = attn_implementation

    ov_model = OVModelForSpeechSeq2Seq.from_pretrained(
        model,
        export=True,
        config=config,
        trust_remote_code=trust_remote_code,
        **({"attn_implementation": attn_implementation} if attn_implementation else {}),
    )
    ov_model.save_pretrained(output_dir)

    tokenizer = AutoTokenizer.from_pretrained(model, trust_remote_code=trust_remote_code)
    export_tokenizer(tokenizer, output_dir)

    # OpenVINO GenAI reads preprocessor_config.json to size the mel filterbank.
    # Without it the pipeline defaults to 80 mel bins, which breaks whisper-large-v3
    # and large-v3-turbo (they use 128). save_pretrained does not emit this file,
    # so copy it from the feature extractor explicitly.
    from transformers import AutoFeatureExtractor

    feature_extractor = AutoFeatureExtractor.from_pretrained(
        model, trust_remote_code=trust_remote_code
    )
    feature_extractor.save_pretrained(output_dir)
    return output_dir


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export a Hugging Face Whisper model to OpenVINO format for audio-transcribe-mcp."
    )
    parser.add_argument(
        "--model",
        default="openai/whisper-large-v3-turbo",
        help="Hugging Face model id or local model path. Default: openai/whisper-large-v3-turbo",
    )
    parser.add_argument(
        "--output",
        default="models/whisper-large-v3-turbo",
        help="Output directory for the OpenVINO model. Default: models/whisper-large-v3-turbo",
    )
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Allow custom model code when loading from Hugging Face.",
    )
    parser.add_argument(
        "--attn-implementation",
        default=None,
        choices=["eager", "sdpa"],
        help="Optional attention implementation override. The default export works on CPU, GPU, and NPU "
        "(NPU requires openvino-genai >= 2026.2 and a current NPU driver).",
    )
    args = parser.parse_args()

    output_dir = export_whisper_model(
        args.model,
        args.output,
        args.trust_remote_code,
        args.attn_implementation,
    )
    print(f"Exported {args.model} to {output_dir}")


if __name__ == "__main__":
    main()
