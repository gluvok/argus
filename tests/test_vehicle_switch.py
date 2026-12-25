"""A doubtful plate may be corrected by a later tier, but never swapped for another vehicle's plate."""

import pytest

from tests.helpers import CAR, TRUCK, run_cascade


def _run(tiers, image_bytes, **kwargs):
    """Run the cascade on fixed reads and return (plate, vehicle box) of every result."""
    response, _ = run_cascade(tiers, image_bytes, **kwargs)
    return [(r.plate, r.vehicle_box) for r in response.results]


SHORT, OTHER = ("KL54H369", 1), ("HR26CD5678", 0)


@pytest.mark.parametrize(
    "tiers",
    [
        {1: {TRUCK: [SHORT]}, 2: {None: [OTHER]}},
        {1: {TRUCK: [SHORT]}, 2: {None: [OTHER, SHORT]}, 4: {None: [OTHER]}},
        {1: {TRUCK: [SHORT]}, 3: {CAR: [OTHER]}},
        {3: {TRUCK: [SHORT]}, 4: {None: [OTHER]}},
    ],
)
def test_background_plate_never_replaces_the_trucks_doubtful_plate(sample_image_bytes, tiers):
    assert _run(tiers, sample_image_bytes) == [("KL54H369", TRUCK)]


def test_same_vehicle_is_corrected_however_different_the_plate(sample_image_bytes):
    tiers = {1: {TRUCK: [("MH117111", 2)]}, 3: {TRUCK: [("MH01CT9150", 0)]}}
    assert _run(tiers, sample_image_bytes) == [("MH01CT9150", TRUCK)]


def test_full_frame_may_correct_the_same_plate_and_keeps_its_vehicle(sample_image_bytes):
    tiers = {1: {TRUCK: [("UP15JT614", 1)]}, 2: {None: [OTHER, ("UP15JT6148", 0)]}}
    assert _run(tiers, sample_image_bytes) == [("UP15JT6148", TRUCK)]


def test_the_larger_vehicle_leads_even_when_read_by_a_later_tier(sample_image_bytes):
    tiers = {1: {CAR: [SHORT]}, 3: {TRUCK: [("MH12AB1234", 0)]}}
    assert _run(tiers, sample_image_bytes) == [("MH12AB1234", TRUCK)]


def test_multi_vehicle_mode_keeps_the_best_read_of_every_vehicle(sample_image_bytes):
    tiers = {1: {TRUCK: [("MH12AB123", 1)], CAR: [OTHER]}, 3: {TRUCK: [("MH12AB1234", 0)]}}
    assert _run(tiers, sample_image_bytes, multi=True) == [("MH12AB1234", TRUCK), ("HR26CD5678", CAR)]


def test_equal_doubt_prefers_the_longer_plate(sample_image_bytes):
    """A RapidOCR read that lost a character beat the full Fast-ALPR read."""
    tiers = {1: {TRUCK: [("MH12AB1234", 1)]}, 3: {TRUCK: [("MH12AB123", 1)]}}
    assert _run(tiers, sample_image_bytes) == [("MH12AB1234", TRUCK)]


@pytest.mark.parametrize(("multi", "count"), [(False, 1), (True, 2)])
def test_consecutive_fleet_numbers_are_two_plates_only_in_multi_vehicle_mode(sample_image_bytes, multi, count):
    """One truck often carries its number twice, so by default a near-identical second plate is a misread of the first."""
    tiers = {2: {None: [("MH12AB1234", 0), ("MH12AB1235", 0)]}}
    assert len(_run(tiers, sample_image_bytes, multi=multi, vehicles=())) == count


def test_plate_read_by_both_engines_wins(sample_image_bytes):
    """RapidOCR read the plate twice, and only its second read agreed with Fast-ALPR."""
    tiers = {1: {TRUCK: [("UP14ET6320", 1)]}, 3: {TRUCK: [("UP14ET8320", 0), ("UP14ET6320", 0)]}}
    assert _run(tiers, sample_image_bytes)[0] == ("UP14ET6320", TRUCK)


def test_agreement_ends_the_cascade(sample_image_bytes):
    tiers = {1: {TRUCK: [SHORT]}, 3: {TRUCK: [SHORT]}, 5: {TRUCK: [("KL54H3699", 0)]}}
    assert _run(tiers, sample_image_bytes) == [("KL54H369", TRUCK)]


def test_one_engine_repeating_itself_is_not_agreement(sample_image_bytes):
    tiers = {1: {TRUCK: [("UP15JT614", 1)]}, 2: {None: [("UP15JT614", 1)]}, 3: {TRUCK: [("UP15JT6148", 0)]}}
    assert _run(tiers, sample_image_bytes) == [("UP15JT6148", TRUCK)]


@pytest.mark.parametrize(("fast", "rapid"), [("KA51NJ8156", "KA51MJ8156"), ("KA51MJ8156", "KA51NJ8156")])
def test_m_beats_n_whichever_engine_read_it(sample_image_bytes, fast, rapid):
    """On tests/images both engines misread M as N, neither ever read N as M."""
    tiers = {1: {TRUCK: [(fast, 1)]}, 3: {TRUCK: [(rapid, 0)]}}
    assert _run(tiers, sample_image_bytes) == [("KA51MJ8156", TRUCK)]


def test_plate_box_tier_reads_what_the_others_could_not(sample_image_bytes):
    assert _run({6: {None: [("KL38F5008", 0)]}}, sample_image_bytes) == [("KL38F5008", None)]


def test_agreement_on_a_background_plate_does_not_give_it_to_the_truck(sample_image_bytes):
    """The car is visible inside the truck's crop, and both engines read its plate."""
    tiers = {1: {TRUCK: [SHORT]}, 2: {None: [OTHER]}, 3: {TRUCK: [("KL54H3699", 0), OTHER]}}
    assert _run(tiers, sample_image_bytes)[0] == ("KL54H3699", TRUCK)


def test_two_engines_do_not_confirm_a_plate_known_to_be_cut_off(sample_image_bytes):
    tiers = {1: {TRUCK: [("UP15JT614", 1)]}, 2: {None: [("UP15JT6148", 1)]}, 3: {TRUCK: [("UP15JT614", 1)]}}
    assert _run(tiers, sample_image_bytes) == [("UP15JT6148", TRUCK)]


def test_later_full_frame_read_of_another_vehicle_does_not_erase_a_correction(sample_image_bytes):
    tiers = {1: {TRUCK: [("UP15JT614", 1)]}, 2: {None: [("UP15JT6148", 1)]}, 4: {None: [OTHER]}}
    assert _run(tiers, sample_image_bytes) == [("UP15JT6148", TRUCK)]


def test_full_frame_correction_prefers_the_exact_plate_to_a_sister_truck(sample_image_bytes):
    tiers = {1: {TRUCK: [("MH12AB1234", 1)]}, 2: {None: [("MH12AB1235", 0), ("MH12AB1234", 0)]}}
    assert _run(tiers, sample_image_bytes) == [("MH12AB1234", TRUCK)]


@pytest.mark.parametrize("seen_first", [{1: {CAR: [OTHER]}}, {2: {None: [OTHER]}}])
def test_cascade_goes_on_while_only_another_vehicle_was_read(sample_image_bytes, seen_first):
    assert _run({**seen_first, 3: {TRUCK: [("MH12AB1234", 0)]}}, sample_image_bytes) == [("MH12AB1234", TRUCK)]
