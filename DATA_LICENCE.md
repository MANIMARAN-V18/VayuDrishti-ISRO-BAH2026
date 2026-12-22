# Data sources and licences

VayuDrishti is a **student research prototype**. It is not an official CPCB, ISRO or Government of India product.
The code in this repository is under the MIT licence (see `LICENSE`). The data below keep their own terms.

## Air-quality station readings (CPCB)
- Source: Central Pollution Control Board (CPCB) continuous ambient air-quality monitoring stations, obtained through the Open Government Data Platform India (data.gov.in), dataset "Real time Air Quality Index from various locations".
- Use: station readings and the daily training data derived from CPCB downloads (`data/raw/`, `data/daily_*.csv`, `data/cpcb_live_cache.json`).
- Terms: the licence is stated on the dataset page on data.gov.in. Please read the current terms there before reusing the data.
- The saved snapshot is not live: the dashboard shows the date and age of the data it uses.

## District boundaries (DataMeet, Census of India 2001)
- Source: DataMeet "maps" project, district boundaries of Census 2001 (https://github.com/datameet/maps).
- Licence: Creative Commons Attribution 2.5 India (CC BY 2.5 IN).
- Changes made by this project: shapes were simplified to reduce file size, state names were changed to the spelling used in this project, and one area named "Data Not Available" is drawn in grey and is not counted as a district.
- File: `data/india_districts_simplified.geojson`.
- Limit: these are 2001 boundaries (for example, Telangana districts appear under Andhra Pradesh).

## Satellite formaldehyde (HCHO)
- Source: Copernicus Sentinel-5P TROPOMI, product `COPERNICUS/S5P/OFFL/L3_HCHO`, read through Google Earth Engine.
- Credit: Contains modified Copernicus Sentinel data (2026), processed by this project.
- Use: a saved 14-day regional mean per district (`data/gee_hcho_cache.json`). It is a regional indicator, not a validated hotspot or source finder.

## Weather and wind
- Source: Open-Meteo (https://open-meteo.com), fetched at report time. Please follow the Open-Meteo terms of use and give credit to Open-Meteo.

## Base map
- The map tiles on the dashboard come from Esri and other providers named in the map's own attribution line.
