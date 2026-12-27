import pytest

from jittor_trl_cuda.prefix import _feature_bytes


@pytest.mark.parametrize("transpose", [False, True])
def test_bfloat16_bits(transpose):
    torch = pytest.importorskip("torch")
    # Signed zeros, distinct NaN payloads and finite values.
    bits = torch.tensor([[0, -32768, 0x7FC1], [0x7FC2, 0x3F80, -16512]], dtype=torch.int16)
    values = bits.view(torch.bfloat16)
    if transpose:
        bits = bits.transpose(0, 1)
        values = values.transpose(0, 1)
    assert _feature_bytes(values, torch) == bits.contiguous().numpy().tobytes()
    assert _feature_bytes(values.flatten()[:1], torch) != _feature_bytes(
        torch.tensor([-0.0], dtype=torch.bfloat16), torch
    )
