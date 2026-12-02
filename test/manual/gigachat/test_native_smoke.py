"""Native request serialization contracts, without loading model weights."""
import ast
import json
import unittest
from pathlib import Path
from unittest.mock import Mock

ROOT = Path(__file__).resolve().parents[3]
tree = ast.parse((ROOT / "benchmark/gigachat4/native_smoke.py").read_text(encoding="utf-8"))
function = next(node for node in tree.body if getattr(node, "name", None) == "health_input_ids")
namespace = {}
exec(compile(ast.Module(body=[function], type_ignores=[]), "native_smoke.py", "exec"), namespace)


class NativeInputTests(unittest.TestCase):
    def test_list_and_batch_encoding_produce_serializable_token_ids(self):
        for encoded in ([1, 2, 3], {"input_ids": [1, 2, 3], "attention_mask": [1, 1, 1]}):
            with self.subTest(encoded=encoded):
                tokenizer = Mock()
                tokenizer.apply_chat_template.return_value = encoded
                inputs = namespace["health_input_ids"](tokenizer)
                self.assertEqual(inputs, [1, 2, 3])
                self.assertEqual(json.loads(json.dumps({"input_ids": inputs}))["input_ids"], inputs)
                self.assertFalse(tokenizer.apply_chat_template.call_args.kwargs["return_dict"])
                self.assertFalse(tokenizer.apply_chat_template.call_args.kwargs["reasoning"])

    def test_invalid_or_batched_token_sequences_fail_before_request(self):
        for encoded in ([], [[1, 2]], [-1], [True], ["1"]):
            with self.subTest(encoded=encoded):
                tokenizer = Mock()
                tokenizer.apply_chat_template.return_value = encoded
                with self.assertRaises(ValueError):
                    namespace["health_input_ids"](tokenizer)


if __name__ == "__main__":
    unittest.main()
