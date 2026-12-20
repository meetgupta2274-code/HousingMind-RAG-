import pytest

from app.evaluation.checks import Truth, money_values, plain_numbers, quotes


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Median price: ₹1.48 crore", [14_800_000]),
        ("about Rs 85 lakh to Rs 1.2 Cr", [8_500_000, 12_000_000]),
        ("₹24.8 L", [2_480_000]),
        ("2.03 crores", [20_300_000]),
    ],
)
def test_money_values(text: str, expected: list[float]) -> None:
    assert money_values(text) == pytest.approx(expected)


def test_plain_numbers_handle_indian_grouping() -> None:
    assert plain_numbers("1,311 listings at ₹9,923 per sq ft, 1,00,000 total") == [
        1311,
        9923,
        100000,
    ]


def test_quotes_allows_rounding() -> None:
    answer = "The average is Rs 2.03 crore and the median is Rs 1.48 crore."
    assert quotes(answer, 20_317_072, money=True)  # 2.03 crore, 0.09 % off
    assert not quotes(answer, 25_000_000, money=True)
    assert quotes("There are 1,311 homes.", 1311, money=False)


def test_truth_from_rows() -> None:
    truth = Truth.from_rows([(100, 10, 1000), (300, 30, 1200), (200, 20, 800)])
    assert truth.count == 3
    assert truth.median_price == 200
    assert truth.mean_price == 200
    assert truth.min_price == 100
    assert truth.median_area == 1000
    assert Truth.from_rows([]).count == 0
