import numpy as np

from guidance._utils import (
    apply_min_p_filter,
    apply_repetition_penalty,
    apply_top_k_and_top_p_filter,
    apply_top_k_only,
)


def test_apply_repetition_penalty_empty_input_ids():
    logits = np.array([1.0, -2.0, 3.0], dtype=np.float32)
    out = apply_repetition_penalty([], logits, {"repetition_penalty": 1.2})
    np.testing.assert_array_equal(out, logits)


def test_apply_repetition_penalty_non_empty_preserves_caller_array():
    logits = np.array([2.0, -2.0, 4.0], dtype=np.float32)
    original = logits.copy()
    out = apply_repetition_penalty([0, 1], logits, {"repetition_penalty": 2.0})
    np.testing.assert_array_equal(logits, original)
    np.testing.assert_allclose(out, np.array([1.0, -4.0, 4.0], dtype=np.float32))


def test_apply_top_k_only_handles_k_gte_vocab_size():
    logits = np.array([1.0, 3.0, 2.0], dtype=np.float32)
    for k in (3, 10, 50):
        out = apply_top_k_only(logits, k)
        np.testing.assert_array_equal(out, logits)


def test_apply_top_k_and_top_p_filter_handles_top_k_gt_vocab_size():
    logits = np.array([1.0, 3.0, 2.0], dtype=np.float32)
    out = apply_top_k_and_top_p_filter(logits, {"top_k": 50})
    np.testing.assert_array_equal(out, logits)


def test_sampling_filters_do_not_mutate_input_logits():
    logits = np.array([1.0, 5.0, 2.0, 0.5], dtype=np.float32)
    original = logits.copy()

    out_top_k = apply_top_k_only(logits, 2)
    np.testing.assert_array_equal(logits, original)
    assert np.isfinite(out_top_k).sum() == 2

    out_top_p = apply_top_k_and_top_p_filter(logits, {"top_p": 0.5})
    np.testing.assert_array_equal(logits, original)
    assert np.isfinite(out_top_p).sum() == 1

    out_min_p = apply_min_p_filter(logits, {"min_p": 0.5})
    np.testing.assert_array_equal(logits, original)
    assert np.isfinite(out_min_p).sum() == 1


def test_sampling_filters_handle_empty_logits():
    empty = np.array([], dtype=np.float32)
    assert apply_top_k_only(empty, 5).size == 0
    assert apply_min_p_filter(empty, {"min_p": 0.1}).size == 0
    assert apply_top_k_and_top_p_filter(empty, {"top_k": 5, "top_p": 0.9}).size == 0
