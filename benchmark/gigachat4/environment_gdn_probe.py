"""GigaChat 4 GDN state/update geometry and input-dtype beta rounding."""
import json
import torch
import torch.nn.functional as F
from sglang.kernels.ops.attention.linear.fused_sigmoid_gating_recurrent import (
    fused_sigmoid_gating_delta_rule_update,
)

torch.manual_seed(9871)
device = "cuda"
report = {"gpu": torch.cuda.get_device_name(), "geometry": {"key_heads": 16,
          "value_heads": 32, "key_dim": 128, "value_dim": 128}, "cases": []}
for batch in (1, 2, 4):
    q = torch.randn(batch, 1, 16, 128, device=device, dtype=torch.bfloat16)
    k = torch.randn_like(q)
    v = torch.randn(batch, 1, 32, 128, device=device, dtype=torch.bfloat16) * 0.1
    a = torch.randn(batch, 1, 32, device=device, dtype=torch.bfloat16)
    b = torch.randn_like(a)
    A_log = torch.randn(32, device=device) * 0.1
    dt_bias = torch.randn(32, device=device, dtype=torch.bfloat16) * 0.1
    original = torch.randn(batch + 1, 32, 128, 128, device=device) * 0.001
    indices = torch.arange(batch-1, -1, -1, device=device, dtype=torch.int32)
    state = original.clone()
    scale = 128 ** -0.5

    def kernel():
        return fused_sigmoid_gating_delta_rule_update(A_log=A_log, a=a,
            dt_bias=dt_bias, softplus_beta=1.0, softplus_threshold=20.0,
            q=q, k=k, v=v, b=b, initial_state_source=state,
            initial_state_indices=indices, scale=scale,
            use_qk_l2norm_in_kernel=True, round_beta_to_input_dtype=True)

    actual = kernel()
    qr = F.normalize(q[:, 0].float(), p=2, dim=-1, eps=1e-6).repeat_interleave(2, dim=1) * scale
    kr = F.normalize(k[:, 0].float(), p=2, dim=-1, eps=1e-6).repeat_interleave(2, dim=1)
    beta = torch.sigmoid(b[:, 0].float()).to(torch.bfloat16).float()
    gate = torch.exp(-A_log.exp()[None] * F.softplus(a[:, 0].float() + dt_bias.float()[None]))
    expected_state = original[indices].float() * gate[:, :, None, None]
    prediction = (expected_state * kr[:, :, None, :]).sum(-1)
    update = (v[:, 0].float() - prediction) * beta[:, :, None]
    expected_state = expected_state + update[:, :, :, None] * kr[:, :, None, :]
    reference = (expected_state * qr[:, :, None, :]).sum(-1)
    error = (actual[:, 0].float() - reference).abs().max().item()
    state_error = (state[indices] - expected_state).abs().max().item()
    torch.testing.assert_close(actual[:, 0].float(), reference, rtol=0.02, atol=0.0001)
    torch.testing.assert_close(state[indices], expected_state, rtol=0.005, atol=0.00005)
    torch.testing.assert_close(state[batch], original[batch], rtol=0, atol=0)
    expected_eager = actual.clone()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            state.copy_(original)
            kernel()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        state.copy_(original)
        captured = kernel()
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(captured, expected_eager, rtol=0, atol=0)
    report["cases"].append({"batch": batch, "max_abs_output_error": error,
       "max_abs_state_error": state_error, "eager": "passed", "graph": "passed",
       "untouched_slot": "passed", "beta_rounding": "bfloat16"})
report["status"] = "passed"
print(json.dumps(report, indent=2))
