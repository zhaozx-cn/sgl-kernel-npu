"""Compare both outputs and the mutated state against the independent reference."""

import pytest

torch = pytest.importorskip("torch")


from tests.python.utils.accuracy import assert_accuracy
from tests.python.utils.common import (
    get_skip_acc_check,
    get_test_impls,
    require_distinct_impls,
    require_test_impl,
)
from tests.python.utils.performance import check_performance
from tests.python.utils.standards import AccuracyStandard

# Qwen3.5 TP1: 16 key heads, 48 value heads (ratio 3), K=V=128. Batch 16 is a
# synthetic decode load, not a captured production batch.
perf_shape = [(16, 16, 48, 128)]


def generate_test_data(shape, dtype):
    batch, num_k_heads, num_v_heads, head_dim = shape
    conv_dim = (2 * num_k_heads + num_v_heads) * head_dim
    slots = batch + 1
    inputs = {
        "qkv": torch.randn(batch, conv_dim, dtype=dtype),
        "z": torch.randn(batch, num_v_heads, head_dim, dtype=dtype),
        "b": torch.randn(batch, num_v_heads, dtype=dtype),
        "a": torch.randn(batch, num_v_heads, dtype=dtype),
        "conv_weight": torch.randn(4, conv_dim, dtype=dtype),
        "a_log": torch.randn(num_v_heads, dtype=torch.float32),
        "dt_bias": torch.randn(num_v_heads, dtype=torch.float32),
        "norm_weight": torch.randn(head_dim, dtype=dtype),
        # Slot 0 is reserved: every request addresses slots 1..B.
        "indices": torch.arange(1, batch + 1, dtype=torch.int32),
        "conv_state": torch.randn(slots, 3, conv_dim, dtype=dtype),
        "ssm_state": torch.randn(
            slots, num_v_heads, head_dim, head_dim, dtype=torch.float32
        ),
    }
    return inputs


@pytest.mark.parametrize(
    "shape",
    [
        pytest.param((4, 4, 4, 128), id="production-tp-batch4"),
        pytest.param((32, 1, 4, 128), id="max-batch-ratio4"),
    ],
)
@pytest.mark.parametrize("dtype", [torch.bfloat16])
def test_mega_gdn_decode(shape, dtype):
    from sgl_kernel_npu.operators.attention.gdn import mega_gdn_decode

    inputs = generate_test_data(shape, dtype)
    conv_state, ssm_state = inputs["conv_state"], inputs["ssm_state"]

    # The Kernel rounds the convolution result, the L2 norms and the normalized
    # output to bf16, so a decode-length comparison stays within bf16 noise.
    standard = {
        str(dtype): AccuracyStandard(atol=0.04, rtol=0.04),
        "torch.float32": AccuracyStandard(atol=0.04, rtol=0.04),
    }
    impl, impl_ref = get_test_impls()
    accuracy_checked = get_skip_acc_check() is not True
    if accuracy_checked:
        require_distinct_impls(mega_gdn_decode, impl, impl_ref)
    else:
        require_test_impl(mega_gdn_decode, impl)

    def run(impl_name, state):
        outputs = mega_gdn_decode(
            inputs["qkv"],
            inputs["z"],
            inputs["b"],
            inputs["a"],
            inputs["conv_weight"],
            state[0],
            inputs["a_log"],
            inputs["dt_bias"],
            state[1],
            inputs["indices"],
            inputs["indices"],
            inputs["norm_weight"],
            impl=impl_name,
        )
        return outputs

    if accuracy_checked:
        actual_state = (conv_state.clone(), ssm_state.clone())
        reference_state = (conv_state.clone(), ssm_state.clone())
        actual = run(impl, actual_state)
        reference = run(impl_ref, reference_state)
        assert_accuracy(actual, reference, standard)
        assert_accuracy(actual_state, reference_state, standard)

    warmup, active = 5, 5
    states = None

    def executor():
        nonlocal states
        # One fresh state per measured call: the operator mutates its slots.
        if states is None:
            states = iter(
                [
                    (conv_state.clone(), ssm_state.clone())
                    for _ in range(1 + warmup + active)
                ]
            )
        return run(impl, next(states))

    executor.func = mega_gdn_decode
    executor.impl = impl
    executor.impl_ref = impl_ref
    executor.accuracy_checked = accuracy_checked
    check_performance(
        executor,
        enable_perf=shape in perf_shape and dtype == torch.bfloat16,
        warmup=warmup,
        active=active,
    )
