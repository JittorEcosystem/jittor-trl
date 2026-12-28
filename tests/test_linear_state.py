import pytest
from jittor_trl_cuda.training import _LinearState


def test_state_ownership():
    state = _LinearState(7, None, None)
    assert not state.has_previous_state(7)
    with pytest.raises(ValueError):
        state.has_previous_state(8)
    with pytest.raises(ValueError):
        state.update_conv_state(object(), 0)
    assert state.update_conv_state(1, 7) == 1
    with pytest.raises(ValueError):
        state.update_conv_state(2, 7)
    assert state.update_recurrent_state(3, 7) == 3
    with pytest.raises(ValueError):
        state.update_recurrent_state(4, 7)
    assert state.layers[7].recurrent_states == 3


def test_decode_slot():
    state = _LinearState(0, 1, 2)
    assert state.has_previous_state(0)
    assert state.layers[0].conv_states == 1
    with pytest.raises(ValueError):
        state.update_conv_state(3, 0)
    with pytest.raises(ValueError):
        state.update_recurrent_state(4, 1)
    assert state.update_recurrent_state(5, 0) == 5
