"""Crossing provision from OpenStreetMap per locality, as counts only (one small Overpass request per circle).

For every locality with at least one judged crossing (locality table of the multilevel analysis), a circle of 5 km
around its point in the CROWD mapping; for localities with >= --min-windows audit windows also 2 and 10 km. One
Overpass request per circle returns a single made element with:

  n_signalised, n_unmarked, n_marked, n_untyped   highway=crossing nodes by type, with the same definitions and
                                                  precedence as scripts/crowd/osm_crossings.py (signalised, then
                                                  unmarked, then marked, the rest untyped)
  n_crossing                                       all highway=crossing nodes
  n_traffic_signals                                highway=traffic_signals nodes
  road_m, main_road_m                              summed length of the ways of the listed classes (all; trunk to
                                                   tertiary) that touch the circle, each with its whole length
and the data timestamp of the answer (osm3s.timestamp_osm_base). No elements are downloaded.

Use of the public instances: one request at a time, at least --pause seconds apart, 429 and Retry-After honoured,
exponential backoff on 5xx and timeouts, another instance after three failures in a row, a generic User-Agent.
Every answer is cached as a small json file (a restart continues), one log line per request.

    uv run --with requests --with pandas python scripts/crowd/osm_provision.py fetch --output-dir DIR
    uv run --with pandas python scripts/crowd/osm_provision.py table --output-dir work/map
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from osm_crossings import MAIN, ROADS, slug  # noqa: E402

# The only public instances that answered on 2026-12-07 evening; others returned an HTML page instead of JSON.
ENDPOINTS = ["https://maps.mail.ru/osm/tools/overpass/api/interpreter",
             "https://overpass-api.de/api/interpreter"]
USER_AGENT = "osm-research-client/1.0"
FIELDS = ("n_crossing", "n_signalised", "n_unmarked", "n_marked", "n_untyped", "n_traffic_signals", "road_m",
          "main_road_m")


def query(radius_m: int, lat: float, lon: float) -> str:
    around = f"around:{radius_m},{lat:.6f},{lon:.6f}"
    return (
        f"[out:json][timeout:180];"
        f"node({around})[highway=crossing]->.c;"
        "(node.c[crossing=traffic_signals];node.c[\"crossing:signals\"=yes];"
        "node.c[crossing_ref~\"^(pelican|toucan|puffin|pegasus)$\"];)->.s;"
        "(.c; - .s;)->.r1;"
        "(node.r1[crossing~\"^(unmarked|no)$\"];node.r1[\"crossing:markings\"=no];)->.u;"
        "(.r1; - .u;)->.r2;"
        "(node.r2[crossing~\"^(marked|zebra|uncontrolled)$\"];node.r2[crossing_ref=zebra];"
        "node.r2[\"crossing:markings\"][\"crossing:markings\"!=\"\"];)->.m;"
        "(.r2; - .m;)->.x;"
        f"node({around})[highway=traffic_signals]->.t;"
        f"way({around})[highway~\"^({ROADS})$\"]->.w;"
        f"way.w[highway~\"^({MAIN})$\"]->.wm;"
        "make stat n_crossing=c.count(nodes),n_signalised=s.count(nodes),n_unmarked=u.count(nodes),"
        "n_marked=m.count(nodes),n_untyped=x.count(nodes),n_traffic_signals=t.count(nodes),"
        "road_m=w.sum(length()),main_road_m=wm.sum(length());out;")


def mapping_points(mapping_csv: Path) -> dict:
    import ast
    points = {}
    with mapping_csv.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            names = [row["locality"]]
            try:
                names += list(ast.literal_eval(row["locality_aka"].replace("[", "['").replace("]", "']")
                                               .replace(",", "','")) if row["locality_aka"] not in ("", "[]") else [])
            except (ValueError, SyntaxError):
                pass
            for name in names:
                points.setdefault((row["country"], name.strip()), (float(row["lat"]), float(row["lon"])))
    return points


def circles(localities_csv: Path, mapping_csv: Path, min_windows: int) -> list[dict]:
    points = mapping_points(mapping_csv)
    out, missing = [], []
    with localities_csv.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if float(row["judged"] or 0) < 1:
                continue
            key = (row["country"], row["locality"])
            if key not in points:
                missing.append(key)
                continue
            lat, lon = points[key]
            radii = (5, 2, 10) if float(row["windows"] or 0) >= min_windows else (5,)
            for radius in radii:
                out.append({"country": row["country"], "locality": row["locality"], "lat": lat, "lon": lon,
                            "radius_km": radius, "dense": len(radii) > 1,
                            "key": f"{slug(row['country'] + '_' + row['locality'])}_{radius}km"})
    if missing:
        print(f"{len(missing)} localities without a mapping point: {missing[:5]}", flush=True)
    # 5 km for localities with >= min_windows windows, then 5 km for the rest, then 2 and 10 km.
    return sorted(out, key=lambda c: (c["radius_km"] != 5, not c["dense"], c["radius_km"]))


def fetch_one(session, circle: dict, raw: Path, log, state: dict, arguments: argparse.Namespace) -> bool:
    """One circle: tries the instances in turn (the first again after a success); True when cached."""
    import requests
    body = query(circle["radius_km"] * 1000, circle["lat"], circle["lon"])
    wait = 10.0
    for _ in range(arguments.attempts):
        time.sleep(max(0.0, arguments.pause - (time.time() - state["last"])))
        url = ENDPOINTS[state["endpoint"]]
        started = time.time()
        status, note, retry_after, ok = -1, "", None, False
        try:
            response = session.post(url, data={"data": body}, timeout=240)
            status = response.status_code
            retry_after = response.headers.get("Retry-After")
            if status == 200:
                answer = response.json()
                stats = [e for e in answer.get("elements", []) if e.get("type") == "stat"]
                ok = len(stats) == 1 and "remark" not in answer
                if not ok:
                    note = str(answer.get("remark", "no stat element"))[:200]
        except (requests.RequestException, ValueError) as error:
            note = type(error).__name__
        state["last"] = time.time()
        seconds = state["last"] - started
        log.write(f"{datetime.now(timezone.utc).isoformat(timespec='seconds')},{circle['key']},{url.split('/')[2]},"
                  f"{status},{seconds:.1f},{int(ok)},\"{note.replace(chr(34), '')}\"\n")
        log.flush()
        if ok:
            record = {k: circle[k] for k in ("country", "locality", "lat", "lon", "radius_km")}
            record.update({k: float(v) for k, v in stats[0]["tags"].items()})
            record["timestamp_osm_base"] = answer.get("osm3s", {}).get("timestamp_osm_base")
            record["endpoint"] = url.split("/")[2]
            record["seconds"] = round(state["last"] - started, 1)
            (raw / f"{circle['key']}.json").write_text(json.dumps(record) + "\n", encoding="utf-8")
            state["endpoint"] = 0
            print(circle["key"], "ok", record["endpoint"], f"{record['seconds']}s", flush=True)
            return True
        # Fail over at once to the next instance; back off when every instance has failed in turn.
        state["endpoint"] = (state["endpoint"] + 1) % len(ENDPOINTS)
        if status == 429 and retry_after and retry_after.isdigit():
            time.sleep(min(float(retry_after), 600.0))
        elif state["endpoint"] == 0:
            time.sleep(wait)
            wait = min(wait * 2, 120.0)
    print(circle["key"], "FAILED", flush=True)
    return False


def fetch(arguments: argparse.Namespace) -> None:
    import requests
    raw = arguments.output_dir / "raw" / "overpass_counts"
    raw.mkdir(parents=True, exist_ok=True)
    log = (arguments.output_dir / "raw" / "overpass_counts_log.csv").open("a", encoding="utf-8")
    todo = [c for c in circles(arguments.localities, arguments.mapping, arguments.min_windows)
            if not (raw / f"{c['key']}.json").exists() and (not arguments.only or c["key"] in arguments.only)]
    if arguments.limit:
        todo = todo[:arguments.limit]
    print(f"{len(todo)} circles to fetch", flush=True)
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})
    state = {"endpoint": 0, "last": 0.0}
    failed = [c for c in todo if not fetch_one(session, c, raw, log, state, arguments)]
    if failed:
        print(f"retrying {len(failed)} failed circles once", flush=True)
        failed = [c for c in failed if not fetch_one(session, c, raw, log, state, arguments)]
    if failed:
        print(f"{len(failed)} circles still missing", flush=True)
        sys.exit(1)
    print("all circles cached", flush=True)


def table(arguments: argparse.Namespace) -> None:
    import pandas as pd
    raw = arguments.output_dir / "raw" / "overpass_counts"
    rows = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(raw.glob("*.json"))]
    out = pd.DataFrame(rows)
    out["road_km"] = out.road_m / 1000
    out["main_road_km"] = out.main_road_m / 1000
    km = out.road_km.where(out.road_km > 0)
    out["facility_per_km"] = (out.n_marked + out.n_signalised) / km
    out["crossing_per_km"] = (out.n_crossing - out.n_unmarked) / km
    out["signals_per_km"] = out.n_traffic_signals / km
    out["typed_share"] = (1 - out.n_untyped / out.n_crossing).where(out.n_crossing > 0)
    out.drop(columns=["road_m", "main_road_m"]).to_csv(arguments.output_dir / "D_osm_locality_measures.csv",
                                                       index=False, float_format="%.6g")
    print(out.groupby("radius_km").size().to_dict(), out.timestamp_osm_base.min(), out.timestamp_osm_base.max())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("fetch", "table"))
    parser.add_argument("--localities", type=Path,
                        default=Path("work/localities/J_localities_primary_qwen.csv"))
    parser.add_argument("--mapping", type=Path, default=Path("mapping.csv"))
    parser.add_argument("--min-windows", type=int, default=9)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--pause", type=float, default=3.0, help="seconds between requests (at least 2)")
    parser.add_argument("--attempts", type=int, default=6, help="requests per circle and pass")
    parser.add_argument("--only", nargs="*", default=None, help="fetch only these circle keys (for tests)")
    parser.add_argument("--limit", type=int, default=0, help="fetch at most this many circles (0: all)")
    arguments = parser.parse_args()
    arguments.pause = max(arguments.pause, 2.0)
    {"fetch": fetch, "table": table}[arguments.step](arguments)


if __name__ == "__main__":
    main()
