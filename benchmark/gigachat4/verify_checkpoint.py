"""Verify the delivered target weights against their pinned upstream SHA256."""
import argparse
import hashlib
import json
from pathlib import Path

REVISION = "af4aac63c24348e7bcfce5c3b8fd57824364fb65"
WEIGHTS = {
    "model-00001-of-00003.safetensors": (16106890632, "fb53585463f5d84653201fe997880738d6221576c16d819508358ea94a9f8433"),
    "model-00002-of-00003.safetensors": (16107177968, "a3b34461dcc6cdcb53ae50a25bc63ae658f3905394bcee976d3fdaa4c89f57c4"),
    "model-00003-of-00003.safetensors": (7823335632, "43e0c93426a1e1b6e41872daea6b51f2c0c6dd9326cba8d290eaf0cd0fc73d4e"),
}
METADATA = {
    "config.json": "383aae4df571c132030baa1df2c5e2457285c078804ab06172c90f81ca025e22",
    "model.safetensors.index.json": "69efd5327678c767a62cb1264f7dc24e8e8da01d0be20208e3a56dcfee8f2ead",
    "tokenizer_config.json": "e7c784db68ecb8b8ac90e0a0f9e8bdd4bfe1d033fb4fec59aeec4968cc88b41c",
    "tokenizer.json": "359786e8a6ef4574d560d34c870ebb129120a0353b4ddd3960c36a50808d72f3",
    "chat_template.jinja": "cb96a0a976937e336330006c3eb2a742ccfa0648a6ba056ce488ebd12d8167f1",
    "configuration_gigachat4.py": "84b06eca3c86c1baf0fa1118828e98ed1834c18c5c20c18ae83c46e77319a22f",
    "modeling_gigachat4.py": "b3ebfbb2e18cb90f638887699a720a9894c28afa2aea58b9c77fa6249e2d7c46",
    "generation_config.json": "4928cb36bb090e69efc46b0ff7d0914b092f0617bd325354a052faae1ca03685",
}


def verify(root):
    files = []
    for name, expected in METADATA.items():
        path = root / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Checkpoint metadata SHA256 mismatch: {name}")
        files.append({"path": name, "size": path.stat().st_size, "sha256": expected})
    for name, (size, expected) in WEIGHTS.items():
        path = root / name
        if path.stat().st_size != size:
            raise ValueError(f"Checkpoint shard size mismatch: {name}")
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != expected:
            raise ValueError(f"Checkpoint shard SHA256 mismatch: {name}")
        files.append({"path": name, "size": size, "sha256": expected})
    config = json.loads((root / "config.json").read_text(encoding="utf-8"))
    if config["architectures"] != ["GigaChat4ForCausalLM"] or config["model_type"] != "gigachat4":
        raise ValueError("Checkpoint architecture differs from the experiment")
    index = json.loads((root / "model.safetensors.index.json").read_text(encoding="utf-8"))
    if set(index["weight_map"].values()) != set(WEIGHTS):
        raise ValueError("Checkpoint index references unexpected shards")
    return {"status": "passed", "repository": "ai-sage/GigaChat4-37B-A4B",
            "revision": REVISION, "files": files,
            "full_attention_layers": config["full_attention_layers"],
            "index_topk": config["index_topk"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.model)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print("PINNED_TARGET_CHECKPOINT_VERIFIED", flush=True)
