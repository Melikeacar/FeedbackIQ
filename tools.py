"""Deterministic, read-only Pandas tools used by the dashboard and agent."""
from __future__ import annotations

import pandas as pd


def _scope(frame: pd.DataFrame, branch: str | None) -> pd.DataFrame:
    return frame if not branch else frame[frame["branch"] == branch]


def get_statistics(frame: pd.DataFrame, branch: str | None = None) -> dict:
    scoped = _scope(frame, branch)
    result = {
        "review_count": int(len(scoped)),
        "sentiment_distribution": scoped["sentiment_label"].value_counts().to_dict(),
        "complaint_count": int(scoped["complaint"].sum()),
        "complaint_rate": round(float(scoped["complaint"].mean() * 100), 1) if len(scoped) else 0,
    }
    if "rating" in scoped.columns and scoped["rating"].notna().any():
        result["average_rating"] = round(float(scoped["rating"].mean()), 2)
    if not branch:
        result["branches"] = get_branch_comparison(frame)
    return result


def get_branch_comparison(frame: pd.DataFrame) -> list[dict]:
    rows = []
    for branch, group in frame.groupby("branch", sort=True):
        row = {"branch": branch, "review_count": int(len(group)), "positive_rate": round(float((group["sentiment"] == "POS").mean() * 100), 1), "negative_rate": round(float((group["sentiment"] == "NEG").mean() * 100), 1), "complaint_rate": round(float(group["complaint"].mean() * 100), 1)}
        if group["rating"].notna().any():
            row["average_rating"] = round(float(group["rating"].mean()), 2)
        rows.append(row)
    return rows


def get_top_complaints(frame: pd.DataFrame, branch: str | None = None, limit: int = 3) -> list[dict]:
    scoped = _scope(frame, branch)
    complaints = scoped[scoped["complaint"]].copy()
    counts = complaints["category_label"].value_counts().head(max(1, min(limit, 8)))
    total = len(scoped) or 1
    return [{"category": category, "count": int(count), "rate": round(float(count / total * 100), 1), "examples": complaints.loc[complaints["category_label"] == category, "review"].head(2).tolist()} for category, count in counts.items()]


def filter_reviews(frame: pd.DataFrame, branch: str | None = None, category: str | None = None, sentiment: str | None = None, has_complaint: bool | None = None, limit: int = 5) -> dict:
    scoped = _scope(frame, branch)
    if category:
        scoped = scoped[scoped["category_label"] == category]
    if sentiment:
        scoped = scoped[scoped["sentiment_label"] == sentiment]
    if has_complaint is not None:
        scoped = scoped[scoped["complaint"] == has_complaint]
    shown = scoped.head(max(1, min(limit, 10)))
    return {"match_count": int(len(scoped)), "reviews": shown[["review_id", "branch", "review", "sentiment_label", "category_label", "complaint"]].to_dict("records")}


def get_category_summary(frame: pd.DataFrame, category: str, branch: str | None = None) -> dict:
    scoped = _scope(frame, branch)
    scoped = scoped[scoped["category_label"] == category]
    result = {"category": category, "review_count": int(len(scoped)), "sentiment_distribution": scoped["sentiment_label"].value_counts().to_dict(), "complaint_rate": round(float(scoped["complaint"].mean() * 100), 1) if len(scoped) else 0}
    if "rating" in scoped.columns and scoped["rating"].notna().any():
        result["average_rating"] = round(float(scoped["rating"].mean()), 2)
    return result
