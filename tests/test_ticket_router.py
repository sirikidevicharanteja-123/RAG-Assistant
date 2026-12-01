import pytest

from examples.ticket_router import classify_ticket, route_support_ticket


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("My invoice is incorrect", "billing"),
        ("I have a question about paid leave", "hr"),
        ("When is my interview?", "hiring"),
        ("What time zone does support use?", "general"),
        ("The invoice issue concerns my leave policy", "general"),
        ("A ticket with an unknown topic", "general"),
    ],
)
def test_ticket_categories_and_edge_cases(text, expected):
    assert classify_ticket(text)[0] == expected
    assert route_support_ticket(text)["category"] == expected


def test_ambiguous_ticket_is_explained_as_general_routing():
    result = route_support_ticket("My invoice charge concerns the leave policy")
    assert result["matched_categories"] == ["billing", "hr"]
    assert "ambiguous" in result["response"]
