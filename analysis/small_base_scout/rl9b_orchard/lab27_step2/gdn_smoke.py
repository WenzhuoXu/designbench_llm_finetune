# fla GDN forward + backward on this node's GPU: checks that tilelang's Hopper kernels compile with CUDA_HOME's nvcc.
import os, torch, torch.nn.functional as F
import tilelang.env as te
from fla.ops.gated_delta_rule import chunk_gated_delta_rule
print("CUDA_HOME", te.CUDA_HOME, "device", torch.cuda.get_device_name(0), flush=True)
torch.manual_seed(0)
B, T, H, K, V = 1, 2048, 4, 128, 128
dev, dt = "cuda", torch.bfloat16
q = torch.randn(B, T, H, K, device=dev, dtype=dt, requires_grad=True)
k = torch.randn(B, T, H, K, device=dev, dtype=dt, requires_grad=True)
v = torch.randn(B, T, H, V, device=dev, dtype=dt, requires_grad=True)
g = F.logsigmoid(torch.randn(B, T, H, device=dev, dtype=torch.float32)).requires_grad_()
beta = torch.rand(B, T, H, device=dev, dtype=dt).requires_grad_()
o, _ = chunk_gated_delta_rule(q, k, v, g, beta, use_qk_l2norm_in_kernel=True)
o.float().pow(2).mean().backward()
fin = all(torch.isfinite(t.grad).all().item() for t in (q, k, v, g, beta))
print("fwd+bwd done; grads finite:", fin, "| |dq|", q.grad.float().norm().item(), flush=True)
