"""Bounded native FP8 trained-indexer arithmetic probe, no model weights."""
import json
import torch
import deep_gemm

torch.manual_seed(4701)
device = "cuda"
q = (torch.randn(4, 64, 128, device=device) * 0.2).to(torch.float8_e4m3fn)
k = (torch.randn(256, 128, device=device) * 0.2).to(torch.float8_e4m3fn)
scale = torch.ones(256, device=device, dtype=torch.float32)
w = torch.rand(4, 64, device=device, dtype=torch.float32)
ks = torch.zeros(4, device=device, dtype=torch.int32)
ke = torch.tensor([65, 129, 191, 256], device=device, dtype=torch.int32)
actual = deep_gemm.fp8_mqa_logits(q, (k, scale), w, ks, ke, clean_logits=False)
reference = torch.zeros_like(actual)
for h in range(64):
    reference.addcmul_((q[:, h].float() @ k.float().T).relu(), w[:, h:h+1])
valid = torch.arange(256, device=device)[None, :] < ke[:, None]
reference.masked_fill_(~valid, 0)
# clean_logits=False leaves columns outside [ks,ke) unspecified, exactly as
# the serving indexer contract does before its explicit selection mask.
torch.testing.assert_close(actual[valid], reference[valid], rtol=0.005, atol=0.005)
graph = torch.cuda.CUDAGraph()
stream = torch.cuda.Stream()
stream.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(stream):
    for _ in range(3):
        deep_gemm.fp8_mqa_logits(q, (k, scale), w, ks, ke, clean_logits=False)
torch.cuda.current_stream().wait_stream(stream)
with torch.cuda.graph(graph, stream=stream):
    captured = deep_gemm.fp8_mqa_logits(q, (k, scale), w, ks, ke, clean_logits=False)
graph.replay()
torch.cuda.synchronize()
torch.testing.assert_close(captured[valid], actual[valid], rtol=0, atol=0)
torch.cuda.synchronize()
print(json.dumps({"status": "passed", "gpu": torch.cuda.get_device_name(),
    "q_shape": list(q.shape), "k_shape": list(k.shape), "lengths": ke.cpu().tolist(),
    "max_abs_error": (actual[valid]-reference[valid]).abs().max().item(),
    "eager": "passed", "graph": "passed", "compared_valid_elements": valid.sum().item()}, indent=2))
