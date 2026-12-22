"""
VayuDrishti — Air Quality Advisory Engine
Reference: Delhi-NCR GRAP framework, not applicable nationwide.
For illustrative academic and research reference only.
100% Free, Secure, and Locally Executed.
"""

def get_grap_stage_and_advisory(aqi):
    """
    Evaluates current or predicted AQI and returns:
    - Stage
    - Reference Action Directives (Delhi-NCR framework, not applicable nationwide)
    - Public Health & Vulnerable Citizen Advisories
    - Status Badge Color & Icon
    """
    if aqi is None:
        aqi = 50

    aqi = float(aqi)

    if aqi > 450:
        stage = "GRAP Stage IV (Severe+ / Emergency)"
        color = "#7F1D1D"
        badge = "🟣 STAGE IV EMERGENCY"
        directives = [
            "Prohibit entry of non-essential commercial trucks into urban perimeter.",
            "Mandate 50% work-from-home capacity for public & private offices.",
            "Suspend physical classes for schools (Nursery to Class 9 & Class 11).",
            "Halt all industrial manufacturing units running on non-approved fuels.",
            "Enforce odd-even vehicular restrictions if sustained for 48+ hours."
        ]
        health_advisories = [
            "Severe risk of respiratory illness even in healthy adults.",
            "Avoid all outdoor activities; close windows and utilize HEPA filtration indoors.",
            "Mandatory medical-grade N95/FFP2 masks if transit is unavoidable."
        ]
        risk_level = "Severe Emergency"

    elif aqi > 400:
        stage = "GRAP Stage III (Severe)"
        color = "#991B1B"
        badge = "🔴 STAGE III SEVERE"
        directives = [
            "Enforce strict ban on all non-essential construction and demolition activities.",
            "Prohibit operation of BS-III Petrol and BS-IV Diesel 4-wheeler passenger vehicles.",
            "Intensify frequency of mechanized road vacuum sweeping and water sprinkling.",
            "Discontinue physical schooling up to Class 5."
        ]
        health_advisories = [
            "High respiratory and cardiovascular impact on sensitive groups.",
            "Avoid morning jogs, outdoor strenuous workouts, and prolonged exposure.",
            "Individuals with asthma or heart conditions must keep emergency inhalers accessible."
        ]
        risk_level = "Severe Hazard"

    elif aqi > 300:
        stage = "GRAP Stage II (Very Poor)"
        color = "#C2410C"
        badge = "🟠 STAGE II VERY POOR"
        directives = [
            "Halt usage of diesel generator sets (except essential hospital/emergency services).",
            "Enhance parking fees across city hubs to discourage private vehicle commuting.",
            "Augment CNG and electric public transit bus & metro operating frequencies.",
            "Target synchronized traffic signal timing at congested bottleneck corridors."
        ]
        health_advisories = [
            "Prolonged exposure may trigger breathing discomfort in general populace.",
            "Wear N95 masks during peak commuter rush hours.",
            "Children and senior citizens should minimize outdoor playground duration."
        ]
        risk_level = "High Hazard"

    elif aqi > 200:
        stage = "GRAP Stage I (Poor)"
        color = "#D97706"
        badge = "🟡 STAGE I POOR"
        directives = [
            "Strict anti-dust enforcement at active RMC and construction plots.",
            "Zero tolerance on open biomass, municipal solid waste, and leaf burning.",
            "Deploy mobile anti-smog water mist canons on major arterial roadways.",
            "Ensure periodic vehicular PUC emission compliance checks."
        ]
        health_advisories = [
            "People with lung diseases should reduce heavy outdoor exertion.",
            "Keep ventilation open during midday when temperature inversion lifts.",
            "Stay adequately hydrated to alleviate throat mucosal irritation."
        ]
        risk_level = "Moderate Alert"

    elif aqi > 100:
        stage = "Pre-GRAP (Moderate)"
        color = "#CA8A04"
        badge = "🟡 PRE-GRAP MODERATE"
        directives = [
            "Routine road dust maintenance and sweeping.",
            "Regular industrial stack emission monitoring."
        ]
        health_advisories = [
            "Air quality is acceptable for healthy individuals.",
            "Unusually sensitive individuals should monitor throat or eye irritation."
        ]
        risk_level = "Moderate"

    else:
        stage = "Clean Atmospheric Baseline"
        color = "#16A34A"
        badge = "🟢 NORMAL / CLEAN"
        directives = [
            "Maintain standard municipal green buffer guidelines.",
            "Continuous ambient monitoring station calibration."
        ]
        health_advisories = [
            "Air quality is ideal for all outdoor activities and exercises.",
            "No protective gear or mask required."
        ]
        risk_level = "Safe"

    return {
        "stage": stage,
        "color": color,
        "badge": badge,
        "risk_level": risk_level,
        "directives": directives,
        "health_advisories": health_advisories
    }

