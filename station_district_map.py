"""Explicit mapping from the 15 training cities to Census 2001 boundary districts."""

STATION_DISTRICT = {
    "Ahmedabad": ("Gujarat", "Ahmadabad"),
    "Bengaluru": ("Karnataka", "Bangalore"),
    "Chennai": ("Tamil Nadu", "Kancheepuram"),
    "Dehradun": ("Uttaranchal", "Dehradun"),
    "Delhi": ("Delhi", "East"),
    "Guwahati": ("Assam", "Kamrup"),
    "Hyderabad": ("Andhra Pradesh", "Rangareddi"),
    "Jodhpur": ("Rajasthan", "Jodhpur"),
    "Kolkata": ("West Bengal", "Kolkata"),
    "Lucknow": ("Uttar Pradesh", "Lucknow"),
    "Mumbai": ("Maharashtra", "Mumbai (Suburban)"),
    "Patna": ("Bihar", "Patna"),
    "Puducherry": ("Puducherry", "Pondicherry"),
    "Raipur": ("Chhattisgarh", "Raipur"),
    "Thiruvananthapuram": ("Kerala", "Thiruvananthapuram"),
}


def _norm_name(value):
    return " ".join(str(value or "").strip().lower().split())


def ground_city_for_district(district, state=None):
    """Return the training city name for an exact Census 2001 district (and optional state)."""
    d_norm = _norm_name(district)
    if not d_norm:
        return None
    s_norm = _norm_name(state) if state is not None else None
    for city, (st_name, dist_name) in STATION_DISTRICT.items():
        if _norm_name(dist_name) == d_norm:
            if s_norm is None or _norm_name(st_name) == s_norm:
                return city
    return None
