import datetime

from rag.filters import build_filter_expr, clean_filters, describe_filters


def test_clean_filters_rejects_non_dict():
    assert clean_filters(None) == {}
    assert clean_filters("CDER") == {}


def test_clean_filters_keeps_valid_values():
    raw = {"organizations": ["cder", "CFSAN", "CDER"], "year_from": "2022", "status": "final"}
    assert clean_filters(raw) == {"organizations": ["CDER", "HFP"], "year_from": 2022, "status": "Final"}


def test_clean_filters_drops_invalid_values():
    next_year = datetime.date.today().year + 2
    raw = {"organizations": ["NOPE"], "year_from": 1800, "year_to": next_year, "status": "withdrawn"}
    assert clean_filters(raw) == {}


def test_clean_filters_drops_reversed_year_range():
    assert clean_filters({"year_from": 2024, "year_to": 2020}) == {}


def test_filter_expr_cannot_be_injected():
    expr = build_filter_expr(clean_filters({"organizations": ['CDER" or 1==1 or "'], "status": 'Final" or 1==1'}), True)
    assert expr is None


def test_build_filter_expr_with_numeric_year():
    expr = build_filter_expr({"organizations": ["CDER"], "year_from": 2022, "status": "Final"}, has_issue_year=True)
    assert expr == (
        '(fda_organization like "%Center for Drug Evaluation and Research%")'
        ' and issue_year >= 2022 and guidance_status == "Final"'
    )


def test_build_filter_expr_year_fallback_uses_issue_date_text():
    expr = build_filter_expr({"year_from": 2023, "year_to": 2024}, has_issue_year=False)
    assert expr == '(issue_date like "%/2023" or issue_date like "%/2024")'


def test_build_filter_expr_empty():
    assert build_filter_expr({}, True) is None


def test_describe_filters():
    assert describe_filters({"organizations": ["CDER"], "year_from": 2022, "status": "Final"}) == "CDER, since 2022, Final"
    assert describe_filters({"year_from": 2021, "year_to": 2021}) == "2021"
    assert describe_filters({"year_to": 2019}) == "through 2019"
