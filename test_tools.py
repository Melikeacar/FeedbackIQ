import pandas as pd

from tools import filter_reviews, get_statistics, get_top_complaints


def sample_frame():
    return pd.DataFrame([
        {"review_id": "1", "branch": "Bodrum", "review": "Kahve güzel", "sentiment": "POS", "sentiment_label": "Olumlu", "category": "PRODUCT", "category_label": "Ürün kalitesi", "complaint": False, "rating": 5},
        {"review_id": "2", "branch": "Bodrum", "review": "Çok bekledim", "sentiment": "NEG", "sentiment_label": "Olumsuz", "category": "SPEED", "category_label": "Servis hızı", "complaint": True, "rating": 2},
        {"review_id": "3", "branch": "HKU", "review": "Personel ilgili", "sentiment": "POS", "sentiment_label": "Olumlu", "category": "STAFF", "category_label": "Personel", "complaint": False, "rating": 4},
    ])


def test_statistics():
    result = get_statistics(sample_frame(), "Bodrum")
    assert result["review_count"] == 2
    assert result["complaint_count"] == 1
    assert result["average_rating"] == 3.5


def test_top_complaints():
    result = get_top_complaints(sample_frame())
    assert result[0]["category"] == "Servis hızı"


def test_filter_limit_and_count():
    result = filter_reviews(sample_frame(), has_complaint=True, limit=10)
    assert result["match_count"] == 1
    assert len(result["reviews"]) == 1
