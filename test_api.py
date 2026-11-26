from fastapi.testclient import TestClient
from service_and_api import ALLOWED_CATEGORIES, app

client = TestClient(app)


def test_health_endpoint():
    res = client.get("/health")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "ok"
    assert data["categories_count"] == 10


def test_valid_ticket_v2():
    res = client.post(
        "/analyze",
        json={
            "ticket": "The promo code SAVE20 says invalid even though my cart is $35.",
            "prompt_version": "v2",
            "simulate_bad_output": False,
        },
    )
    assert res.status_code == 200
    data = res.json()
    assert data["category"] in ALLOWED_CATEGORIES
    assert data["category"] == "Promo_Voucher"
    assert data["prompt_version"] == "v2"
    assert data["human_review_required"] is True
    assert data["summary"].endswith((".", "!", "?"))


def test_valid_ticket_v1():
    res = client.post(
        "/analyze",
        json={
            "ticket": "My burger arrived, but the fries are missing from the bag.",
            "prompt_version": "v1",
        },
    )
    assert res.status_code == 200
    data = res.json()
    assert data["category"] == "Missing_Items"
    assert data["prompt_version"] == "v1"


def test_blank_ticket_rejected():
    res = client.post(
        "/analyze",
        json={"ticket": "   \n\t  ", "prompt_version": "v2"},
    )
    assert res.status_code == 422


def test_simulated_bad_output_returns_502():
    res = client.post(
        "/analyze",
        json={
            "ticket": "Order is 45 minutes late.",
            "prompt_version": "v2",
            "simulate_bad_output": True,
        },
    )
    assert res.status_code == 502
    assert "failed schema validation" in res.json()["detail"].lower()


if __name__ == "__main__":
    test_health_endpoint()
    test_valid_ticket_v2()
    test_valid_ticket_v1()
    test_blank_ticket_rejected()
    test_simulated_bad_output_returns_502()
    print("All API tests passed!")