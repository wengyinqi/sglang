"""Import the exact target adapter and trained-DSA/GDN serving backends."""
import inspect
import json
from sglang.srt.models.gigachat4 import GigaChat4ForCausalLM, GigaChat4DecoderLayer
from sglang.srt.configs.gigachat4 import GigaChat4Config
from sglang.srt.layers.attention.dsa_backend import DeepseekSparseAttnBackend
from sglang.srt.layers.attention.linear.gdn_backend import GDNAttnBackend
from sglang.srt.mem_cache.memory_pool import HybridLinearKVPool
from sglang.srt.mem_cache.hisparse_memory_pool import HiSparseDSATokenToKVPool
from sglang.srt.entrypoints import http_server

print(json.dumps({"status": "passed", "http_entrypoint": http_server.__file__, "classes": {
    cls.__name__: inspect.getfile(cls) for cls in [GigaChat4ForCausalLM,
    GigaChat4DecoderLayer, GigaChat4Config, DeepseekSparseAttnBackend,
    GDNAttnBackend, HybridLinearKVPool, HiSparseDSATokenToKVPool]
}}, indent=2))
