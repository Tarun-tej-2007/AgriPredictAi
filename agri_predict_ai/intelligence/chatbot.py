from __future__ import annotations

from intelligence.recommendation import recommend_crops


def ask_chatbot(
    query: str,
    soil_type: str,
    rainfall: float,
    temperature: float,
) -> str:
    text = query.strip().lower()

    if "what crop" in text or "which crop" in text or "crop should" in text:
        recommendations = recommend_crops(
            soil_type=soil_type,
            rainfall=rainfall,
            temperature=temperature,
            top_n=3,
        )
        crops = ", ".join([str(r["crop"]) for r in recommendations])
        return f"Based on current projections, the best crops are: {crops}."

    if "rain" in text and "yield" in text:
        return "Rainfall strongly affects yield. Very low rainfall can reduce growth, while very high rainfall can create flood stress."

    if "price" in text and "sell" in text:
        return "Use the supply-chain recommendation tab to choose the month with the highest predicted price."

    if "hello" in text or "hi" in text:
        return "Hello! Ask me about crop selection, rainfall impact, yield, demand, or selling strategy."

    return "I can help with crop recommendation, yield impact, weather risk, and selling decisions."
