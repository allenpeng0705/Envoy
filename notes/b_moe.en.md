# Stage B notes

Read this next to the numbered steps in `envoy/model/moe.py`. The attention block is unchanged. `configs/a_gpt.yaml` is the dense model these numbers are compared with.

## What changed

The MLP inside each block is now a router and four copies of that same MLP. A token is sent to one expert (Switch top-1). The other three experts are weights this token does not multiply.

```
logits = router(x)                         # (tokens, experts)
P = softmax(logits)
expert = argmax(P)
y = P[expert] * MLP_expert(x)
aux = n_experts * sum_i(f_i * P_mean_i)
```

`f_i` is the fraction of tokens whose hard choice was expert `i`. The gradient of `f` is stopped. `P_mean_i` is the average softmax probability of expert `i`, and that is the path the router learns through. When `f` and `P` are both uniform, `aux = 1`. When one expert takes every token and nearly all the probability, `aux` rises toward `n_experts` (4 here). The trainer adds `0.01 * aux`, the coefficient from the Switch paper.

`capacity_factor: 0` means a chosen token always runs. Switch normally caps each expert at about `1.25 * tokens / experts` and drops the overflow. The drop is implemented; the toy config leaves it off so the histogram is the router's real decision.

## Same shape, different cost

Profiled with vocabulary 65, context 256, on `configs/a_gpt.yaml` and `configs/b_moe.yaml`.

| | Stored parameters | Active parameters | Train FLOPs/token |
|---|---:|---:|---:|
| Dense baseline | 10,646,784 | 10,646,784 | 70,958,592 |
| 4 experts, top-1 | 31,889,664 | 10,656,000 | 71,013,888 |

Stored parameters are 3.00 times the dense model. Train FLOPs per token are 1.0008 times, because the extra weights are the idle experts and `6N` uses the active count. The 9,216 extra active parameters are the routers: 6 layers, each `384 * 4`.

## First measured run

CPU, `configs/b_moe_cpu.yaml` (4 layers, width 128, 4 experts, 2,370,816 stored, 797,952 active), 40 steps, seed 1337. The dense CPU smoke in the stage A notes went from validation loss 4.201 to 2.703. This run is the same width and the same step count, with the MLP replaced.

| Step | Train loss | Val loss | Balance | Expert fraction |
|---|---:|---:|---:|---|
| 0 | 4.267 | 4.258 |  |  |
| 10 | 3.764 |  | 1.174 | 0.42 0.13 0.25 0.20 |
| 25 | 2.839 | 2.839 |  |  |
| 40 | 2.749 | 2.765 | 1.096 | 0.30 0.17 0.32 0.21 |

Balance stayed near 1, not near 4, so the router did not collapse onto one expert. Every expert kept a share of the tokens. Loss moved about as far as the dense smoke. That is not a finished comparison: both runs are 40 steps. The profile table above is the FLOP claim. A real comparison is the full `a_gpt` and `b_moe` configs trained for the same number of steps.

## Failure modes

- The router's hard choice is differentiated. `f` has to be detached, or the assignment is not a real gradient.
- An exact tie in the router sends every token to expert 0, because `topk` breaks ties toward the lowest index. Training jitter (`router_jitter: 0.01`) and a random gate init are what avoid a permanent tie.
- Forgetting `moe_aux_weight` lets one expert collect every token. The idle experts then get no token gradient and stay random.
- Counting idle experts inside `6N` makes the FLOP number grow with the parameter count and hides the reason to use MoE.
