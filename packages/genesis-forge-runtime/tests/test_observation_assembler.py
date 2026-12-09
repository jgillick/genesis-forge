"""Observation assembly: ordering, scaling, history, and auto-filled entries.

The assembler must reproduce ObservationManager's output exactly. These tests pin
the observable behavior; genesis-forge's parity gate proves the equivalence against
the live torch pipeline.
"""

from __future__ import annotations

import numpy as np
import pytest

from genesis_forge_runtime import (
    ObservationAssembler,
    ObservationEntry,
    ObservationError,
    ObservationLayout,
)


def layout(*entries: ObservationEntry, history_length: int = 1) -> ObservationLayout:
    return ObservationLayout(entries=tuple(entries), history_length=history_length)


def simple_layout(history_length: int = 1) -> ObservationLayout:
    return layout(
        ObservationEntry(name="gyro", size=3, scale=0.25),
        ObservationEntry(name="dof_pos", size=2, scale=2.0),
        history_length=history_length,
    )


"""Ordering and scaling"""


def test_entries_are_ordered_and_scaled_per_the_layout():
    assembler = ObservationAssembler(simple_layout())

    obs = assembler.assemble({"gyro": [4.0, 8.0, 12.0], "dof_pos": [1.0, 3.0]})

    # gyro scaled by 0.25, dof_pos by 2.0, concatenated in layout order.
    np.testing.assert_allclose(obs, [1.0, 2.0, 3.0, 2.0, 6.0])


def test_output_is_float32_and_correctly_sized():
    assembler = ObservationAssembler(simple_layout())

    obs = assembler.assemble({"gyro": [0, 0, 0], "dof_pos": [0, 0]})

    assert obs.dtype == np.float32
    assert obs.shape == (5,)
    assert assembler.output_size == 5


def test_a_scale_of_one_passes_values_through():
    assembler = ObservationAssembler(layout(ObservationEntry(name="raw", size=2)))

    np.testing.assert_allclose(assembler.assemble({"raw": [7.0, -7.0]}), [7.0, -7.0])


def test_assemble_does_not_mutate_the_callers_array():
    assembler = ObservationAssembler(
        layout(ObservationEntry(name="gyro", size=2, scale=10.0))
    )
    supplied = np.array([1.0, 2.0], dtype=np.float32)

    assembler.assemble({"gyro": supplied})

    np.testing.assert_allclose(supplied, [1.0, 2.0])


def test_accepts_scalars_lists_and_arrays():
    assembler = ObservationAssembler(
        layout(
            ObservationEntry(name="scalar", size=1),
            ObservationEntry(name="listy", size=2),
            ObservationEntry(name="arrayish", size=2),
        )
    )

    obs = assembler.assemble(
        {
            "scalar": 5.0,
            "listy": [1.0, 2.0],
            "arrayish": np.array([[3.0, 4.0]]),  # flattened
        }
    )

    np.testing.assert_allclose(obs, [5.0, 1.0, 2.0, 3.0, 4.0])


"""Clipping -- before the scale, in the raw units the caller supplies"""


def test_a_clipped_entry_is_bounded_before_it_is_scaled():
    assembler = ObservationAssembler(
        layout(ObservationEntry(name="dof_vel", size=3, clip=(-10.0, 10.0), scale=0.1))
    )

    obs = assembler.assemble({"dof_vel": [50.0, 0.0, -50.0]})

    # clip first: (10, 0, -10) * 0.1. Scale first would leave (5, 0, -5).
    np.testing.assert_allclose(obs, [1.0, 0.0, -1.0])


def test_an_unclipped_entry_passes_large_values_through():
    assembler = ObservationAssembler(layout(ObservationEntry(name="raw", size=1)))

    np.testing.assert_allclose(assembler.assemble({"raw": [1e6]}), [1e6])


def test_clipping_does_not_mutate_the_callers_array():
    assembler = ObservationAssembler(
        layout(ObservationEntry(name="dof_vel", size=2, clip=(-1.0, 1.0)))
    )
    supplied = np.array([5.0, -5.0], dtype=np.float32)

    assembler.assemble({"dof_vel": supplied})

    np.testing.assert_allclose(supplied, [5.0, -5.0])


def test_the_listing_does_not_mention_the_clip():
    """Like the scale: the caller supplies raw readings, the assembler bounds them."""
    assembler = ObservationAssembler(
        layout(ObservationEntry(name="dof_vel", size=2, clip=(-100.0, 100.0)))
    )

    assert "100" not in assembler.describe_inputs()


"""History stacking"""


def test_history_is_concatenated_newest_first():
    assembler = ObservationAssembler(
        layout(ObservationEntry(name="value", size=1), history_length=2)
    )

    first = assembler.assemble({"value": 1.0})
    # Nothing has been observed before, so the older slot is still zero.
    np.testing.assert_allclose(first, [1.0, 0.0])

    second = assembler.assemble({"value": 2.0})
    np.testing.assert_allclose(second, [2.0, 1.0])

    third = assembler.assemble({"value": 3.0})
    np.testing.assert_allclose(third, [3.0, 2.0])


def test_history_length_three_drops_the_oldest_tick():
    assembler = ObservationAssembler(
        layout(ObservationEntry(name="value", size=1), history_length=3)
    )

    for tick in (1.0, 2.0, 3.0):
        assembler.assemble({"value": tick})
    fourth = assembler.assemble({"value": 4.0})

    np.testing.assert_allclose(fourth, [4.0, 3.0, 2.0])


def test_returned_vectors_are_independent_snapshots():
    """The internal buffer is reused, so a returned vector must not alias it."""
    assembler = ObservationAssembler(
        layout(ObservationEntry(name="value", size=1), history_length=2)
    )

    first = assembler.assemble({"value": 1.0})
    assembler.assemble({"value": 2.0})

    np.testing.assert_allclose(first, [1.0, 0.0])


def test_single_tick_history_returns_an_independent_copy():
    assembler = ObservationAssembler(layout(ObservationEntry(name="value", size=1)))

    first = assembler.assemble({"value": 1.0})
    assembler.assemble({"value": 2.0})

    np.testing.assert_allclose(first, [1.0])


def test_reset_clears_history_back_to_zeros():
    assembler = ObservationAssembler(
        layout(ObservationEntry(name="value", size=1), history_length=2)
    )
    assembler.assemble({"value": 1.0})
    assembler.assemble({"value": 2.0})

    assembler.reset()

    np.testing.assert_allclose(assembler.assemble({"value": 9.0}), [9.0, 0.0])


"""Entries that echo the policy's own previous output

The bundle does not mark these out -- they are ordinary inputs, passed the same
way as a sensor reading, just read off the processor instead. What matters is that
the caller passes them at all, so a forgotten feedback wire raises instead of
silently feeding zeros forever.
"""


def fed_back_layout() -> ObservationLayout:
    return layout(
        ObservationEntry(name="gyro", size=2),
        ObservationEntry(name="actions", size=2),
    )


def test_a_fed_back_value_is_placed_like_any_other_entry():
    assembler = ObservationAssembler(fed_back_layout())

    obs = assembler.assemble({"gyro": [1.0, 2.0], "actions": [0.5, -0.5]})

    np.testing.assert_allclose(obs, [1.0, 2.0, 0.5, -0.5])


def test_forgetting_the_feedback_wire_raises_rather_than_reading_zeros():
    """The whole point of passing it explicitly: omitting it is loud, not silent."""
    assembler = ObservationAssembler(fed_back_layout())

    with pytest.raises(ObservationError) as error:
        assembler.assemble({"gyro": [1.0, 2.0]})

    message = str(error.value)
    assert "actions" in message
    assert "gyro, actions" in message  # the full set is listed, so nothing is guessed


"""Error paths"""


def test_missing_entry_names_the_entry():
    assembler = ObservationAssembler(simple_layout())

    with pytest.raises(ObservationError) as error:
        assembler.assemble({"gyro": [1.0, 2.0, 3.0]})

    assert "dof_pos" in str(error.value)


def test_wrong_size_names_the_entry_and_both_sizes():
    assembler = ObservationAssembler(simple_layout())

    with pytest.raises(ObservationError) as error:
        assembler.assemble({"gyro": [1.0, 2.0], "dof_pos": [1.0, 2.0]})

    message = str(error.value)
    assert "gyro" in message
    assert "3" in message and "2" in message


def test_unknown_name_is_rejected_with_the_valid_names():
    assembler = ObservationAssembler(simple_layout())

    with pytest.raises(ObservationError) as error:
        assembler.assemble(
            {"gyro": [1.0, 2.0, 3.0], "dof_pos": [1.0, 2.0], "gyroo": [0.0]}
        )

    message = str(error.value)
    assert "gyroo" in message
    assert "gyro" in message


def test_a_superfluous_name_is_rejected_even_though_it_is_harmless():
    """A stray key cannot corrupt the vector, but it means the loop has drifted
    from the bundle -- so it is reported rather than quietly ignored."""
    assembler = ObservationAssembler(simple_layout())

    with pytest.raises(ObservationError) as error:
        assembler.assemble(
            {"gyro": [4.0, 8.0, 12.0], "dof_pos": [1.0, 3.0], "extra_sensor": [0.0]}
        )

    assert "extra_sensor" in str(error.value)


def test_non_numeric_value_is_reported_with_the_entry_name():
    assembler = ObservationAssembler(layout(ObservationEntry(name="gyro", size=1)))

    with pytest.raises(ObservationError) as error:
        assembler.assemble({"gyro": "not-a-number"})

    assert "gyro" in str(error.value)


"""Listings"""


def test_describe_inputs_lists_every_value_to_supply():
    assembler = ObservationAssembler(fed_back_layout())

    text = assembler.describe_inputs()

    assert "Values to supply each tick" in text
    assert "gyro" in text
    assert "actions" in text


def test_a_non_finite_sensor_reading_is_refused_with_the_sensor_named():
    """A dead IMU should fail here, not one step later inside the policy."""
    assembler = ObservationAssembler(simple_layout())

    with pytest.raises(ObservationError) as error:
        assembler.assemble({"gyro": [1.0, float("nan"), 3.0], "dof_pos": [1.0, 2.0]})

    message = str(error.value)
    assert "gyro" in message
    assert "non-finite" in message
    assert "[1]" in message  # says which element


def test_the_listing_does_not_mention_the_scale():
    """It lists what to supply, and the caller supplies raw readings."""
    assembler = ObservationAssembler(
        layout(ObservationEntry(name="dof_velocity", size=2, scale=0.05, units="rad/s"))
    )

    text = assembler.describe_inputs()

    assert "dof_velocity (2 values), in rad/s" in text
    assert "0.05" not in text  # a scale here would read as an instruction


def test_the_caller_supplies_raw_readings():
    """Pre-scaling would apply the factor twice; this pins which way it works."""
    assembler = ObservationAssembler(
        layout(ObservationEntry(name="dof_velocity", size=2, scale=0.05))
    )

    np.testing.assert_allclose(
        assembler.assemble({"dof_velocity": [10.0, 20.0]}), [0.5, 1.0]
    )


"""Padding"""


def padded_layout() -> ObservationLayout:
    return layout(
        ObservationEntry(name="gyro", size=3),
        ObservationEntry(name="head_cmd", size=2, padding=True),
        ObservationEntry(name="dof_pos", size=2),
    )


def test_padding_is_filled_with_zeros_when_not_supplied():
    assembler = ObservationAssembler(padded_layout())

    obs = assembler.assemble({"gyro": [1.0, 2.0, 3.0], "dof_pos": [4.0, 5.0]})

    assert obs.tolist() == [1.0, 2.0, 3.0, 0.0, 0.0, 4.0, 5.0]


def test_padding_zeros_are_clipped_and_scaled_like_training():
    """Training runs the padding function's zeros through clip and scale too."""
    assembler = ObservationAssembler(
        layout(
            ObservationEntry(
                name="pad", size=2, padding=True, clip=(0.5, 1.0), scale=2.0
            )
        )
    )

    assert assembler.assemble({}).tolist() == [1.0, 1.0]


def test_a_supplied_padding_value_is_still_used():
    """Robot code written before padding was filled for you keeps working."""
    assembler = ObservationAssembler(padded_layout())

    obs = assembler.assemble(
        {"gyro": [0.0] * 3, "head_cmd": [7.0, 8.0], "dof_pos": [0.0] * 2}
    )

    assert obs[3:5].tolist() == [7.0, 8.0]


def test_padding_is_left_out_of_the_inputs_to_supply():
    assembler = ObservationAssembler(padded_layout())

    assert [entry.name for entry in assembler.inputs] == ["gyro", "dof_pos"]
    assert "head_cmd" not in assembler.describe_inputs()


def test_padding_round_trips_and_defaults_to_off_in_older_bundles():
    entry = ObservationEntry(name="head_cmd", size=2, padding=True)
    assert ObservationEntry.from_dict(entry.to_dict(), where="test") == entry

    older = ObservationEntry.from_dict({"name": "gyro", "size": 3}, where="test")
    assert older.padding is False
    assert "padding" not in older.to_dict()
