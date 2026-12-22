import torch

from specdecode.engine import LLM, SamplingParams, load_model
from specdecode.quant.eval import perplexity
from specdecode.quant.quantize import (
    Int4Linear,
    Int8Linear,
    dequantize_int4,
    dequantize_int8,
    quantize_int4,
    quantize_int8,
    quantize_model,
    unpack_int4,
    weight_bytes,
)


def test_int8_roundtrip_error_bound():
    w = torch.randn(64, 256)
    q, s = quantize_int8(w)
    assert q.dtype == torch.int8 and s.shape == (64,)
    err = (dequantize_int8(q, s, torch.float32) - w).abs()
    assert torch.all(err <= s.float()[:, None] * 0.5 + 1e-3)  # half a step (fp16 scale rounding slack)


def test_int4_pack_unpack_exact():
    q = torch.randint(0, 16, (8, 256), dtype=torch.uint8)
    packed = q[:, 0::2] | (q[:, 1::2] << 4)
    assert torch.equal(unpack_int4(packed), q)


def test_int4_roundtrip_error_bound():
    w = torch.randn(32, 512)
    p, s, z = quantize_int4(w, 128)
    assert p.shape == (32, 256) and s.shape == (32, 4)
    deq = dequantize_int4(p, s, z, 128, torch.float32)
    step = s.float().repeat_interleave(128, dim=1)
    assert torch.all((deq - w).abs() <= step * 0.5 + 1e-2 * step + 1e-4)


def test_quant_linear_outputs_close():
    lin = torch.nn.Linear(256, 64, bias=True)
    x = torch.randn(5, 256)
    ref = lin(x)
    rel8 = (Int8Linear(lin)(x) - ref).norm() / ref.norm()
    rel4 = (Int4Linear(lin)(x) - ref).norm() / ref.norm()
    assert rel8 < 0.01 and rel4 < 0.15 and rel8 < rel4


def test_quantized_model_ppl_and_memory(tiny128_dir):
    """On a 128-divisible tiny model: INT8 near-lossless, INT4 a small loss, memory shrinks."""
    path = tiny128_dir
    # score on the model's own samples so perplexity is well below vocab size
    gen = LLM(load_model(path, torch.float32, "cpu"), dtype="fp32", device="cpu", num_blocks=256, seed=0)
    ids = torch.tensor(
        gen.generate([[1, 2, 3]], SamplingParams(temperature=1.0, max_tokens=1500, ignore_eos=True))[
            0
        ].token_ids
    )
    ppl = {}
    sizes = {}
    for scheme in ["fp32", "int8", "int4"]:
        m = quantize_model(load_model(path, torch.float32, "cpu"), scheme if scheme != "fp32" else "none")
        ppl[scheme] = perplexity(m, ids, window=256)
        sizes[scheme] = weight_bytes(m)
    assert abs(ppl["int8"] - ppl["fp32"]) / ppl["fp32"] < 0.01
    assert abs(ppl["int4"] - ppl["fp32"]) / ppl["fp32"] < 0.10
    assert sizes["int8"] < sizes["fp32"] and sizes["int4"] < sizes["int8"]
    # the engine runs unchanged on a quantized model
    m = quantize_model(load_model(path, torch.float32, "cpu"), "int4")
    out = LLM(m, dtype="fp32", device="cpu", num_blocks=64).generate(
        [list(range(10))], SamplingParams(temperature=0, max_tokens=5, ignore_eos=True)
    )[0]
    assert len(out.token_ids) == 5
