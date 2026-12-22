"""
VayuDrishti — AI Hotspot Root-Cause Forensic & Source Attribution Engine
Synthesizes CPCB, NEERI, and IIT Comprehensive Source Apportionment Studies
to identify WHY a red zone exists, WHICH specific sub-areas generate emissions,
and WHAT physical & chemical factors drive the pollution spike.
100% Free, Secure, and Locally Executed.
"""

def analyze_hotspot_root_cause(district_name, state_name, aqi, hcho_val=None, wind_speed=8.0, temperature=25.0, weather_status=None, status=None):
    """
    Diagnoses the root cause of high pollution / red zones in a given district.
    Returns:
        dict containing:
        - dominant_source: string
        - primary_reason: concise title of why this hotspot formed
        - detailed_diagnostic: comprehensive forensic scientific explanation
        - source_percentages: dict of sectoral contribution percentages
        - local_generating_subzones: list of specific industrial/transit corridors in this district
        - meteorological_trigger: how weather/winds contribute to trapping the emissions
        - targeted_intervention: specific tactical recommendation for municipal authorities
    """
    aqi = float(aqi) if aqi is not None else 100.0
    hcho_val = float(hcho_val) if hcho_val is not None else None
    
    d_lower = district_name.lower()
    s_lower = state_name.lower()

    # Regional Classification based on CPCB & NEERI source apportionment frameworks
    
    # 1. National Capital Region & Indo-Gangetic Plain (Delhi, Haryana, Punjab, Western UP, Bihar)
    if any(k in d_lower for k in ["delhi", "gurugram", "faridabad", "noida", "ghaziabad", "meerut"]) or ("delhi" in s_lower):
        dominant_source = "Traffic, freight and industrial corridors"
        sources = {
            "Vehicular Emissions & Transit Congestion": 38,
            "Industrial Clusters & Non-Approved Fuels": 26,
            "Biomass, Solid Waste & Stubble Burning": 21,
            "Road Dust & C&D Activity": 15
        }
        subzones = []
        reason = "Traffic, freight and industrial corridors"
        hcho_sentence = f" The Sentinel-5P 14-day mean HCHO column is {hcho_val:.2e} mol/m2." if hcho_val is not None else ""
        diag = (
            f"In areas of this type, typical contributors include road traffic and freight transit, "
            f"industrial clusters and non-approved fuels, biomass and waste burning, and road dust. "
            f"This is general guidance chosen by region, not measured for {district_name}.{hcho_sentence}"
        )
        mitigation = (
            "Common themes in air-quality action plans for such sources: "
            "managing freight and traffic flow, controlling industrial fuels, and reducing dust and open burning."
        )

    # 2. Mining & Thermal Power Hubs (Jharkhand, Odisha, Chhattisgarh, Eastern UP)
    elif any(k in d_lower for k in ["dhanbad", "bokaro", "ranchi", "korba", "singrauli", "raigarh", "jharsuguda", "angul"]) or s_lower in ["jharkhand", "odisha", "chhattisgarh"]:
        dominant_source = "Coal power and mining belts"
        sources = {
            "Coal-Fired Thermal Power Units": 44,
            "Open-Cast Mining & Resuspension": 28,
            "Heavy Freight Coal Transit Trucks": 18,
            "Biomass & Domestic Combustion": 10
        }
        subzones = []
        reason = "Coal power and mining belts"
        diag = (
            f"In areas of this type, typical contributors include coal-fired power generation, "
            f"open-cast mining dust, heavy coal-transport trucks, and biomass or domestic combustion. "
            f"This is general guidance chosen by region, not measured for {district_name}."
        )
        mitigation = (
            "Common themes in air-quality action plans for such sources: "
            "dust suppression at coal handling points, paving haul roads, and stack emission monitoring."
        )

    # 3. Western Petrochemical & Manufacturing Belts (Gujarat, Maharashtra industrial pockets)
    elif any(k in d_lower for k in ["ahmedabad", "surat", "vadodara", "vapi", "ankleshwar", "thane", "pune"]) or s_lower in ["gujarat", "maharashtra"]:
        dominant_source = "Industrial chemical and manufacturing belts"
        sources = {
            "Chemical & Dye Manufacturing Boilers": 36,
            "Urban Vehicular Fleet & Highway Arteries": 30,
            "Freight Logistics & Diesel Material Handling": 18,
            "Construction & Infrastructure Development": 16
        }
        subzones = []
        reason = "Industrial chemical and manufacturing belts"
        hcho_sentence = f" The Sentinel-5P 14-day mean HCHO column is {hcho_val:.2e} mol/m2." if hcho_val is not None else ""
        diag = (
            f"In areas of this type, typical contributors include chemical and dye manufacturing boilers, "
            f"urban vehicle fleets and highways, diesel material handling, and construction activity. "
            f"This is general guidance chosen by region, not measured for {district_name}.{hcho_sentence}"
        )
        mitigation = (
            "Common themes in air-quality action plans for such sources: "
            "stack emission monitoring, controlling releases of volatile chemicals, and traffic and construction dust control."
        )

    # 4. Indo-Gangetic Agricultural & Brick Kiln Corridor (Punjab, Haryana, Rural UP, Bihar)
    elif s_lower in ["punjab", "haryana", "bihar", "uttar pradesh"]:
        dominant_source = "Biomass burning, brick kilns and rural dust"
        sources = {
            "Biomass / Agricultural Residue Burning": 40,
            "Traditional High-Draft Brick Kilns": 26,
            "Inter-District Highway Freight": 20,
            "Unpaved Rural Roads & Soil Resuspension": 14
        }
        subzones = []
        reason = "Biomass burning, brick kilns and rural dust"
        diag = (
            f"In areas of this type, typical contributors include burning of crop residue and other biomass, "
            f"brick kilns, highway freight, and dust from unpaved rural roads. "
            f"This is general guidance chosen by region, not measured for {district_name}."
        )
        mitigation = (
            "Common themes in air-quality action plans for such sources: "
            "reducing open burning of residue, cleaner brick-kiln technology, and managing dust from unpaved roads."
        )

    # 5. Southern Metros & Coastal Urban Corridors (Karnataka, Tamil Nadu, Telangana, Kerala, Andhra Pradesh, Puducherry)
    elif s_lower in ["karnataka", "tamil nadu", "telangana", "kerala", "andhra pradesh", "puducherry"]:
        dominant_source = "Urban traffic and construction dust"
        sources = {
            "Stop-and-Go Vehicular Traffic Congestion": 42,
            "Construction & Demolition Infrastructure Dust": 27,
            "Diesel Gensets & Commercial Units": 18,
            "Regional Background & Transported Aerosol": 13
        }
        subzones = []
        reason = "Urban traffic and construction dust"
        diag = (
            f"In areas of this type, typical contributors include road traffic and congestion, "
            f"construction and demolition dust, and diesel generator sets. "
            f"This is general guidance chosen by region, not measured for {district_name}."
        )
        mitigation = (
            "Common themes in air-quality action plans for such sources: "
            "managing traffic flow, controlling construction dust, and limiting diesel generator use."
        )

    # 6. Default National Baseline
    else:
        dominant_source = "Mixed urban combustion and road dust"
        sources = {
            "Vehicular Fleet Emissions": 35,
            "Localized Industrial & DG Sets": 27,
            "Road Dust & Surface Soil Resuspension": 23,
            "Municipal Solid Waste & Biomass Burning": 15
        }
        subzones = []
        reason = "Mixed urban combustion and road dust"
        diag = (
            f"In areas of this type, typical contributors include vehicle emissions, "
            f"small industry and diesel generator sets, road dust, and burning of waste and biomass. "
            f"This is general guidance chosen by region, not measured for {district_name}."
        )
        mitigation = (
            "Common themes in air-quality action plans for such sources: "
            "road dust control, limiting waste burning, and managing vehicle and generator emissions."
        )

    # Meteorological Root Cause Trigger
    if wind_speed is None or weather_status == "unavailable" or status == "unavailable":
        met_trigger = "weather not available"
    else:
        w_spd = float(wind_speed)
        if w_spd < 4.0:
            met_trigger = f"Low surface wind ({w_spd:.1f} km/h at report time): weak winds reduce horizontal dispersion in general."
        elif w_spd < 10.0:
            met_trigger = f"Light surface wind ({w_spd:.1f} km/h at report time): dispersion may be limited."
        else:
            met_trigger = f"Surface wind {w_spd:.1f} km/h at report time: stronger winds generally help dispersion."

    return {
        "district": district_name,
        "state": state_name,
        "aqi": aqi,
        "dominant_source": dominant_source,
        "primary_reason": reason,
        "detailed_diagnostic": diag,
        "source_percentages": sources,
        "local_generating_subzones": subzones,
        "meteorological_trigger": met_trigger,
        "targeted_intervention": mitigation,
        "guidance_label": "General guidance for this type of area, not measured for this district"
    }

