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


FRONT_CAR = (400, 300, 700, 520)  # parked in front of the truck, so the truck's crop shows it too
ON_FRONT_CAR = (500, 440, 570, 460)  # where the truck's crop shows the car's plate


def test_plate_of_a_car_in_front_is_not_taken_for_the_trucks(sample_image_bytes):
    tiers = {1: {TRUCK: [(*OTHER, ON_FRONT_CAR)]}, 3: {TRUCK: [("MH12AB1234", 0, (100, 440, 190, 460))]}}
    assert _run(tiers, sample_image_bytes, vehicles=(TRUCK, FRONT_CAR)) == [("MH12AB1234", TRUCK)]


def test_plate_of_a_car_in_front_is_returned_as_the_cars(sample_image_bytes):
    tiers = {1: {TRUCK: [(*OTHER, ON_FRONT_CAR)]}}
    assert _run(tiers, sample_image_bytes, vehicles=(TRUCK, FRONT_CAR)) == [("HR26CD5678", FRONT_CAR)]


def test_plate_position_is_relative_to_its_crop(sample_image_bytes):
    """The same spot in the crop of a truck standing further right is outside the car."""
    truck = (300, 0, 900, 500)
    tiers = {1: {truck: [("MH12AB1234", 0, ON_FRONT_CAR)]}}
    assert _run(tiers, sample_image_bytes, vehicles=(truck, FRONT_CAR)) == [("MH12AB1234", truck)]


def test_scan_goes_on_to_the_next_vehicle_when_a_crop_shows_only_another_ones_plate(sample_image_bytes):
    second_truck = (700, 0, 1100, 450)
    tiers = {1: {TRUCK: [(*OTHER, ON_FRONT_CAR)], second_truck: [("MH12AB1234", 0)]}}
    assert _run(tiers, sample_image_bytes, vehicles=(TRUCK, second_truck, FRONT_CAR)) == [("MH12AB1234", second_truck)]


def test_a_cars_clean_read_beats_the_doubtful_one_from_the_trucks_crop(sample_image_bytes):
    tiers = {1: {TRUCK: [("HR26CD567", 1, ON_FRONT_CAR), ("MH12AB1234", 0)], FRONT_CAR: [OTHER]}}
    assert _run(tiers, sample_image_bytes, multi=True, vehicles=(TRUCK, FRONT_CAR)) == [("MH12AB1234", TRUCK), ("HR26CD5678", FRONT_CAR)]


def test_multi_vehicle_mode_goes_on_until_every_vehicle_is_read(sample_image_bytes):
    tiers = {1: {TRUCK: [("MH12AB1234", 0)]}, 3: {CAR: [OTHER]}}
    response, scanned = run_cascade(tiers, sample_image_bytes, multi=True)
    assert [(r.plate, r.vehicle_box) for r in response.results] == [("MH12AB1234", TRUCK), ("HR26CD5678", CAR)]
    assert scanned == [(1, TRUCK), (1, CAR), (2, None), (3, CAR)], "a vehicle whose plate is certain is not scanned again"


def test_multi_vehicle_mode_stops_early_when_every_vehicle_is_read(sample_image_bytes):
    _, scanned = run_cascade({1: {TRUCK: [("MH12AB1234", 0)], CAR: [OTHER]}}, sample_image_bytes, multi=True)
    assert scanned == [(1, TRUCK), (1, CAR)]


SISTER = "MH12AB1235"  # one digit from the truck's MH12AB1234, as on two trucks of one fleet


@pytest.mark.parametrize(
    "tiers",
    [
        {2: {None: [(SISTER, 0)]}},  # the full frame shows only the other vehicle's plate
        {4: {None: [("MH12AB1284", 0)]}},  # a misread
    ],
)
def test_certain_plate_is_not_changed_while_the_other_vehicles_are_read(sample_image_bytes, tiers):
    found = _run({1: {TRUCK: [("MH12AB1234", 0)]}, **tiers}, sample_image_bytes, multi=True)
    assert found[0] == ("MH12AB1234", TRUCK)


def test_certain_plate_of_a_car_in_front_is_not_changed_by_the_trucks_crop(sample_image_bytes):
    tiers = {1: {FRONT_CAR: [OTHER]}, 3: {TRUCK: [("HR26CD5673", 0, ON_FRONT_CAR)]}}
    assert _run(tiers, sample_image_bytes, multi=True, vehicles=(TRUCK, FRONT_CAR)) == [("HR26CD5678", FRONT_CAR)]


def test_full_frame_read_of_one_vehicle_does_not_correct_another_with_a_similar_plate(sample_image_bytes):
    tiers = {1: {TRUCK: [("MH12AB1234", 0)], CAR: [(SISTER, 1)]}, 2: {None: [("MH12AB1234", 0)]}}
    assert _run(tiers, sample_image_bytes, multi=True) == [("MH12AB1234", TRUCK), (SISTER, CAR)]


@pytest.mark.parametrize(
    ("tiers", "car_plate"),
    [
        # Whose plate the full frame shows is only known once the crops are read.
        ({1: {CAR: [(SISTER, 1)]}, 2: {None: [("MH12AB1234", 0)]}, 3: {TRUCK: [("MH12AB1234", 0)], CAR: [(SISTER, 0)]}}, SISTER),
        # The full frame completes the truck's plate; it is not the car's as well.
        ({1: {TRUCK: [("MH12AB123", 1)], CAR: [(SISTER, 1)]}, 2: {None: [("MH12AB1234", 0)]}}, SISTER),
    ],
)
def test_similar_plates_of_two_vehicles_are_both_returned(sample_image_bytes, tiers, car_plate):
    assert _run(tiers, sample_image_bytes, multi=True) == [("MH12AB1234", TRUCK), (car_plate, CAR)]


def test_full_frame_correction_can_still_change_while_other_vehicles_are_read(sample_image_bytes):
    tiers = {1: {TRUCK: [("MH12AB1234", 1)]}, 2: {None: [(SISTER, 0)]}, 4: {None: [("MH12AB1234", 0), (SISTER, 0)]}}
    assert _run(tiers, sample_image_bytes, multi=True) == [("MH12AB1234", TRUCK)]


def test_cut_off_copy_of_a_plate_is_not_a_second_vehicles_plate(sample_image_bytes):
    """Two overlapping boxes show one plate, and the smaller crop cuts it off."""
    tiers = {1: {TRUCK: [OTHER], FRONT_CAR: [("HR26CD567", 1)]}, 2: {None: [OTHER]}}
    assert _run(tiers, sample_image_bytes, multi=True, vehicles=(TRUCK, FRONT_CAR)) == [("HR26CD5678", TRUCK)]


@pytest.mark.parametrize("multi", [False, True])
def test_shared_misread_of_m_as_n_does_not_beat_a_read_with_the_m(sample_image_bytes, multi):
    tiers = {
        1: {TRUCK: [("KA51NJ8156", 1, ON_FRONT_CAR)]},
        3: {TRUCK: [("KA51NJ8156", 1, ON_FRONT_CAR)], FRONT_CAR: [("KA51MJ8156", 0)]},
    }
    assert _run(tiers, sample_image_bytes, multi=multi, vehicles=(TRUCK, FRONT_CAR)) == [("KA51MJ8156", FRONT_CAR)]


@pytest.mark.parametrize("multi", [False, True])
def test_agreement_of_both_engines_counts_even_beside_a_cleaner_misread(sample_image_bytes, multi):
    """RapidOCR reads the car twice: as Fast-ALPR did in the truck's crop, and wrongly but surely in the car's own."""
    tiers = {
        1: {TRUCK: [("UP14ET6320", 1, ON_FRONT_CAR)]},
        3: {TRUCK: [("UP14ET6320", 1, ON_FRONT_CAR)], FRONT_CAR: [("UP14ET8320", 0)]},
    }
    assert _run(tiers, sample_image_bytes, multi=multi, vehicles=(TRUCK, FRONT_CAR)) == [("UP14ET6320", FRONT_CAR)]


def test_multi_mode_does_not_wait_for_vehicles_without_a_visible_plate(sample_image_bytes):
    """A car seen from the side would otherwise send every photo through all six tiers."""
    tiers = {1: {TRUCK: [("DL01AB1234", 0)]}, 3: {CAR: [("HR26CD5678", 0)]}}
    _, used = run_cascade(tiers, sample_image_bytes, multi=True, seen={CAR: []})
    assert used == [(1, TRUCK), (1, CAR)]
    resp, _ = run_cascade(tiers, sample_image_bytes, multi=True)  # a plate was seen on the car, so it is worth a second look
    assert [r.plate for r in resp.results] == ["DL01AB1234", "HR26CD5678"]


def test_multi_mode_still_reads_vehicles_without_a_visible_plate_when_a_later_tier_runs_anyway(sample_image_bytes):
    tiers = {3: {TRUCK: [("DL01AB1234", 0)], CAR: [("HR26CD5678", 0)]}}
    resp, used = run_cascade(tiers, sample_image_bytes, multi=True, seen={CAR: []})
    assert [r.plate for r in resp.results] == ["DL01AB1234", "HR26CD5678"]
    assert used == [(1, TRUCK), (1, CAR), (2, None), (3, TRUCK), (3, CAR)]


def test_largest_vehicle_is_read_even_if_no_plate_was_seen_on_it(sample_image_bytes):
    """The detector misses some plates, and this is the vehicle on the scale."""
    tiers = {1: {CAR: [("HR26CD5678", 0)]}, 3: {TRUCK: [("DL01AB1234", 0)]}}
    for multi in (False, True):
        resp, _ = run_cascade(tiers, sample_image_bytes, multi=multi, seen={TRUCK: []})
        assert resp.results[0].plate == "DL01AB1234"


def test_single_mode_still_tries_every_vehicle(sample_image_bytes):
    resp, _ = run_cascade({3: {CAR: [("HR26CD5678", 0)]}}, sample_image_bytes, seen={TRUCK: [], CAR: []})
    assert [r.plate for r in resp.results] == ["HR26CD5678"]


def test_multi_mode_waits_for_a_car_whose_plate_was_seen_only_in_the_trucks_crop(sample_image_bytes):
    tiers = {1: {TRUCK: [("MH12AB1234", 0), ("HR26CD567", 1, ON_FRONT_CAR)]}, 3: {FRONT_CAR: [OTHER]}}
    found = _run(tiers, sample_image_bytes, multi=True, vehicles=(TRUCK, FRONT_CAR), seen={TRUCK: [ON_FRONT_CAR], FRONT_CAR: []})
    assert found == [("MH12AB1234", TRUCK), ("HR26CD5678", FRONT_CAR)]


def test_multi_mode_does_not_wait_for_a_vehicle_that_only_shows_anothers_plate(sample_image_bytes):
    """The van's crop shows nothing but the plate of the car in front of it."""
    van, car = (650, 0, 1000, 400), (700, 200, 900, 380)
    tiers = {1: {TRUCK: [("MH12AB1234", 0)], car: [OTHER]}}
    _, used = run_cascade(tiers, sample_image_bytes, multi=True, vehicles=(TRUCK, van, car), seen={van: [(100, 300, 150, 320)], car: [(50, 100, 100, 120)]})
    assert used == [(1, TRUCK), (1, van), (1, car)]
