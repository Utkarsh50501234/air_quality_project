"""
Central Pollution Control Board (CPCB) National Air Quality Index (NAQI) Calculation
Standard breakpoint and sub-index interpolation according to Ministry of Environment,
Forest & Climate Change (MoEFCC), Government of India.
"""

from typing import Dict, Any, Tuple, Optional

# CPCB PM2.5 Breakpoints (24-hour average in ug/m3) and AQI sub-index ranges
# (B_low, B_high, I_low, I_high, Category, Color, Health Advisory)
CPCB_PM25_BREAKPOINTS = [
    (0.0, 30.0, 0, 50, "Good", "#10B981", "Air quality is satisfactory. Minimal health impact."),
    (30.1, 60.0, 51, 100, "Satisfactory", "#22C55E", "Acceptable air quality. Minor breathing discomfort to sensitive people."),
    (60.1, 90.0, 101, 200, "Moderate", "#F59E0B", "Breathing discomfort to people with lung disease, asthma, and heart conditions."),
    (90.1, 120.0, 201, 300, "Poor", "#F97316", "Breathing discomfort to most people on prolonged exposure."),
    (120.1, 250.0, 301, 400, "Very Poor", "#EF4444", "Respiratory illness on prolonged exposure. Significant risk for sensitive groups."),
    (250.1, 500.0, 401, 500, "Severe", "#7F1D1D", "Healthy people affected. Serious health impacts for people with existing diseases.")
]


def calculate_pm25_subindex(pm25_value: float) -> Tuple[int, str, str, str]:
    """
    Computes standard CPCB sub-index for PM2.5 using linear piecewise interpolation:
    I = I_low + ((I_high - I_low) / (B_high - B_low)) * (C - B_low)
    
    Returns:
        (aqi_value, category, color, advisory)
    """
    if pm25_value < 0:
        pm25_value = 0.0

    # Cap calculation safely at upper bound while classifying accurately
    for b_low, b_high, i_low, i_high, category, color, advisory in CPCB_PM25_BREAKPOINTS:
        if pm25_value <= b_high:
            subindex = i_low + ((i_high - i_low) / (b_high - b_low)) * (pm25_value - b_low)
            return round(subindex), category, color, advisory

    # If exceeding 500 ug/m3 (Off-scale Severe / Hazardous)
    excess_subindex = min(500, round(400 + (pm25_value - 250.0) * 0.4))
    return excess_subindex, "Severe", "#7F1D1D", "Emergency conditions. Entire population likely to be affected."


def get_aqi_details(aqi_val: int) -> Dict[str, Any]:
    """Returns category metadata for an existing AQI numerical value."""
    if aqi_val <= 50:
        return {"category": "Good", "color": "#10B981", "advisory": "Minimal impact."}
    elif aqi_val <= 100:
        return {"category": "Satisfactory", "color": "#22C55E", "advisory": "Minor breathing discomfort to sensitive people."}
    elif aqi_val <= 200:
        return {"category": "Moderate", "color": "#F59E0B", "advisory": "Breathing discomfort with lung, asthma or heart issues."}
    elif aqi_val <= 300:
        return {"category": "Poor", "color": "#F97316", "advisory": "Breathing discomfort to most people on prolonged exposure."}
    elif aqi_val <= 400:
        return {"category": "Very Poor", "color": "#EF4444", "advisory": "Respiratory illness on prolonged exposure."}
    else:
        return {"category": "Severe", "color": "#7F1D1D", "advisory": "Severe health impacts across the entire population."}
