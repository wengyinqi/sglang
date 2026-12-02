"""Bounded H800 FA3 probe for GigaChat's BF16 512+64 MLA geometry."""
import json
import torch
from sgl_kernel.flash_attn import flash_attn_with_kvcache


def run():
    torch.manual_seed(1701)
    report = {"gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
              "geometry": {"heads": 32, "kv_heads": 1, "latent": 512, "rope": 64}, "cases": []}
    for page_size in (64, 256):
        for length in (65, 129, 2049):
            blocks = (length + page_size - 1) // page_size
            k = torch.randn(blocks, page_size, 1, 64, device="cuda", dtype=torch.bfloat16) * 0.1
            v = torch.randn(blocks, page_size, 1, 512, device="cuda", dtype=torch.bfloat16) * 0.1
            q = torch.randn(1, 1, 32, 64, device="cuda", dtype=torch.bfloat16) * 0.1
            qv = torch.randn(1, 1, 32, 512, device="cuda", dtype=torch.bfloat16) * 0.1
            table = torch.arange(blocks, dtype=torch.int32, device="cuda").view(1, -1)
            lens = torch.tensor([length], dtype=torch.int32, device="cuda")
            scale = 192 ** -0.5

            def kernel():
                return flash_attn_with_kvcache(q=q, k_cache=k, v_cache=v, qv=qv,
                    page_table=table, cache_seqlens=lens, softmax_scale=scale,
                    causal=True, softcap=0.0, num_splits=1)

            actual = kernel()
            keys = k.reshape(-1, 64)[:length].float()
            vals = v.reshape(-1, 512)[:length].float()
            scores = (q[0, 0].float() @ keys.T + qv[0, 0].float() @ vals.T) * scale
            reference = scores.softmax(-1) @ vals
            error = (actual[0, 0].float() - reference).abs().max().item()
            torch.testing.assert_close(actual[0, 0].float(), reference, rtol=0.02, atol=0.0005)
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    kernel()
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                captured = kernel()
            graph.replay()
            torch.cuda.synchronize()
            torch.testing.assert_close(captured, actual, rtol=0, atol=0)
            report["cases"].append({"page_size": page_size, "length": length,
                "max_abs_error": error, "eager": "passed", "graph": "passed"})
    report["status"] = "passed"
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    run()
