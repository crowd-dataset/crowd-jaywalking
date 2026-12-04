"""Country controls for the infrastructure models, one row per country of the country tables.

GDP per capita (PPP, constant 2021 international $, World Bank) and the urban share of the population (UN World
Urbanization Prospects estimates), latest year up to 2025, both from Our World in Data grapher CSVs; road deaths
per 100,000, median age and Gini from the CROWD mapping (the value most of the country's rows carry).

    uv run python scripts/crowd/country_controls.py owid_gdp.csv owid_urban.csv --mapping mapping.csv \
        --countries docs/infrastructure_by_country.csv --output docs/country_controls.csv
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

OWID_NAMES = {"Türkiye": "Turkey", "Hong Kong": "Hong Kong", "Gambia": "Gambia"}


def latest(path: Path, column_index: int = 3) -> dict[str, tuple[int, float]]:
    values = {}
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        next(reader)
        for row in reader:
            if len(row) <= column_index or not row[column_index] or int(row[2]) > 2025:
                continue
            if row[0] not in values or int(row[2]) > values[row[0]][0]:
                values[row[0]] = (int(row[2]), float(row[column_index]))
    return values


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("gdp", type=Path)
    parser.add_argument("urban", type=Path)
    parser.add_argument("--mapping", type=Path, default=Path("mapping.csv"))
    parser.add_argument("--countries", type=Path, default=Path("docs/infrastructure_by_country.csv"))
    parser.add_argument("--output", type=Path, default=Path("docs/country_controls.csv"))
    arguments = parser.parse_args()

    gdp, urban = latest(arguments.gdp), latest(arguments.urban)
    mapped = defaultdict(lambda: defaultdict(Counter))
    with arguments.mapping.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            for field in ("traffic_mortality", "med_age", "gini"):
                if row[field] not in ("", "nan"):
                    mapped[row["country"]][field][float(row[field])] += 1
    with arguments.countries.open(encoding="utf-8", newline="") as handle:
        countries = [row["country"] for row in csv.DictReader(handle)]

    rows, missing = [], []
    for country in sorted(countries):
        name = OWID_NAMES.get(country, country)
        row = {"country": country}
        for key, source in (("gdp_pc_ppp", gdp), ("urban_pct", urban)):
            year, value = source.get(name, (None, None))
            row[key] = "" if value is None else f"{value:.1f}"
            row[f"{key}_year"] = year or ""
            if value is None:
                missing.append(f"{country} {key}")
        for field in ("traffic_mortality", "med_age", "gini"):
            counts = mapped[country][field]
            row[field] = counts.most_common(1)[0][0] if counts else ""
            if not counts:
                missing.append(f"{country} {field}")
        rows.append(row)
    with arguments.output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} countries; missing: {', '.join(missing) or 'none'}")


if __name__ == "__main__":
    main()
