def clamp(value, low=0, high=100):
    if value is None:
        return 50
    return max(low, min(high, value))


def compute_scores(row, thresholds):
    ndvi = row.get("NDVI")
    ndmi = row.get("NDMI")
    lst = row.get("LST_C")
    precip = row.get("PRECIP_MM")

    # Puntajes simples para un prototipo educativo.
    # En fase 2 se reemplazan por anomalías contra histórico 5-10 años.
    ndvi_score = clamp(((ndvi or 0) / 0.60) * 100)
    ndmi_score = clamp(((ndmi or 0) / 0.45) * 100)
    lst_score = clamp(100 - max(0, ((lst or 25) - 28) / 12 * 100))
    precip_score = clamp(((precip or 0) / 180) * 100)

    return {
        "ndvi_score": ndvi_score,
        "ndmi_score": ndmi_score,
        "lst_score": lst_score,
        "precip_score": precip_score,
    }


def risk_level(row, weights, thresholds):
    scores = compute_scores(row, thresholds)
    total = sum(scores[k] * weights.get(k, 0) for k in scores)

    if total >= thresholds["risk_low_min"]:
        level = "BAJO"
        color = "#2e7d32"
        emoji = "🟢"
        recommendation = "Condiciones relativamente normales. Mantener monitoreo periódico."
    elif total >= thresholds["risk_medium_min"]:
        level = "MEDIO"
        color = "#f9a825"
        emoji = "🟡"
        recommendation = "Revisar vegetación litoral, manglares y fuentes de agua cercanas."
    else:
        level = "ALTO"
        color = "#c62828"
        emoji = "🔴"
        recommendation = "Priorizar inspección de campo y comunicar alerta a actores locales."

    return {
        "riesgo": level,
        "color": color,
        "emoji": emoji,
        "puntaje": round(total, 1),
        "recomendacion": recommendation,
        **{k: round(v, 1) for k, v in scores.items()},
    }
