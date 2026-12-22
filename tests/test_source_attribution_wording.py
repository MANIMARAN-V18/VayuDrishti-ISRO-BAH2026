import unittest

from source_attribution_engine import analyze_hotspot_root_cause


class TestSourceAttributionWording(unittest.TestCase):
    def test_all_archetypes_neutral_honest_wording(self):
        cases = [
            ("Adilabad", "Andhra Pradesh", 248.0, 1.5e-4, 7.5, 28.0, "ok"),
            ("Delhi", "Delhi", 330.0, 2.1e-4, 3.2, 22.0, "ok"),
            ("Pune", "Maharashtra", 145.0, 1.2e-4, 12.4, 27.0, "ok"),
            ("Ahmadabad", "Gujarat", 180.0, None, 8.0, 30.0, "ok"),
            ("Raipur", "Chhattisgarh", 190.0, None, 5.5, 26.0, "ok"),
            ("Patna", "Bihar", 260.0, None, None, None, "unavailable"),
            ("Jaipur", "Rajasthan", 160.0, None, 9.0, 25.0, "ok"),
        ]
        forbidden = [
            "Marine",
            "Port ",
            "Metro Rail",
            "Outer Ring",
            "Anand Vihar",
            "Okhla",
            "Mandate",
            "mandate",
            "Deploy",
            "stems primarily",
            "is caused by",
            "is driven by",
            "is fueled by",
            "insufficient to disperse",
        ]

        for dist, state, aqi, hcho, wind, temp, w_status in cases:
            res = analyze_hotspot_root_cause(
                district_name=dist,
                state_name=state,
                aqi=aqi,
                hcho_val=hcho,
                wind_speed=wind,
                temperature=temp,
                weather_status=w_status,
            )
            parts = [
                str(res.get("dominant_source", "")),
                str(res.get("primary_reason", "")),
                str(res.get("detailed_diagnostic", "")),
                str(res.get("meteorological_trigger", "")),
                str(res.get("targeted_intervention", "")),
                str(res.get("guidance_label", "")),
                " ".join(str(k) for k in res.get("source_percentages", {}).keys()),
                " ".join(str(x) for x in res.get("local_generating_subzones", [])),
            ]
            combined = " ".join(parts)

            for word in forbidden:
                self.assertNotIn(
                    word,
                    combined,
                    f"Forbidden phrase {word!r} found for ({dist}, {state}): {combined}",
                )
            self.assertIn("not measured", combined)
            self.assertEqual(res.get("local_generating_subzones"), [])


if __name__ == "__main__":
    unittest.main()
