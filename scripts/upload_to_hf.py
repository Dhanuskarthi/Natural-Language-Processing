"""Helper script to upload CompressRoute INT8 ONNX models and tokenizers to Hugging Face Hub.

Run locally after getting a Write token from https://huggingface.co/settings/tokens:
    python scripts/upload_to_hf.py
"""

import getpass
import os
from huggingface_hub import HfApi


FILES_TO_UPLOAD = [
    ("models/onnx/student_distilled_int8.onnx", "student_distilled_int8.onnx"),
    ("models/onnx/baseline_distilbert_int8.onnx", "baseline_distilbert_int8.onnx"),
    ("models/onnx/teacher_bert_int8.onnx", "teacher_bert_int8.onnx"),
    ("models/student_distilled/tokenizer.json", "student_distilled/tokenizer.json"),
    ("models/baseline_distilbert/tokenizer.json", "baseline_distilbert/tokenizer.json"),
    ("models/teacher_bert/tokenizer.json", "teacher_bert/tokenizer.json"),
]


def main() -> None:
    repo_id = os.environ.get("HF_REPO_ID") or input("Enter Hugging Face repo id (e.g. Dhanuskarthi/compressroute-banking77): ").strip()
    token = os.environ.get("HF_TOKEN") or getpass.getpass("Enter Hugging Face Write token (hidden): ").strip()

    if not repo_id or not token:
        print("Error: Both repo_id and token are required.")
        return

    api = HfApi(token=token)
    api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True)
    print(f"Repository ready: https://huggingface.co/{repo_id}")

    for local_path, repo_path in FILES_TO_UPLOAD:
        if not os.path.exists(local_path):
            print(f"Skipping missing file: {local_path}")
            continue
        size_mb = os.path.getsize(local_path) / (1024 * 1024)
        print(f"Uploading {local_path} ({size_mb:.1f} MB) -> {repo_path}...")
        api.upload_file(
            path_or_fileobj=local_path,
            path_in_repo=repo_path,
            repo_id=repo_id,
            repo_type="model",
        )

    print("\nAll uploads complete!")
    print(f'Now add this to Streamlit Cloud -> App Settings -> Secrets:\nHF_REPO_ID = "{repo_id}"')


if __name__ == "__main__":
    main()
