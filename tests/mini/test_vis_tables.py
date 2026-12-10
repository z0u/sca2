from mini.vis import number, spread, spread_key


def test_number_uses_a_typographic_minus_and_drops_the_sign_of_zero():
    assert number(-0.25) == "−0.25"
    assert number(-0.001) == "0.00"
    assert number(3.14159, ".1f") == "3.1"


def test_spread_is_the_median_with_max_over_min():
    html = spread([0.1, 4.1, 4.4], ".1f")
    assert html.startswith('<span class="spread"')
    assert '4.1<span class="spread-bounds"><sup>4.4</sup><sub>0.1</sub></span>' in html


def test_spread_bolds_the_numbers_past_a_threshold():
    html = spread([-0.01, 0.0, 0.03], strong=lambda v: v > 0.02)
    assert "<sup><strong>0.03</strong></sup>" in html
    assert '<sub><span class="minus">−</span>0.01</sub>' in html
    assert html.count("<strong>") == 1


def test_a_single_value_gets_an_empty_bounds_box():
    assert spread(0.59) == '<span class="spread">0.59<span class="spread-bounds" aria-hidden="true"></span></span>'
    assert spread([0.59, float("nan")]) == spread(0.59)


def test_spread_takes_a_generator_and_handles_no_values():
    assert "<sup>3.00</sup>" in spread(x for x in (1, 2, 3))
    assert spread([]) == "–"


def test_spread_key_is_written_in_the_notation():
    key = spread_key("seeds", "A stored row gives")
    assert key.startswith("A stored row gives <span")
    assert "<sup>max</sup><sub>min</sub>" in key
    assert key.endswith("over the seeds.")
