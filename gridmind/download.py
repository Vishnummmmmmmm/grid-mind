"""Fetch the raw open datasets in parallel. Safe to re-run: finished files are skipped."""
from __future__ import annotations

import csv
import sys
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
UA = {"User-Agent": "Mozilla/5.0 (research data client)"}
_A = "https://www.ausgrid.com.au/-/media/Documents/Data-to-share/Solar-home-electricity-data/Solar-home-half-hour-data---1-July-{a}-to-30-June-{b}.zip"
_OLD = "https://www.ausgrid.com.au/-/media/Files/About-Us/Sharing-Information/"
AUSGRID = {
    2010: (_A.format(a=2010, b=2011), "https://web.archive.org/web/20180416141132id_/" + _OLD + "Ausgrid-solar-home-electricity-data-201011-new.zip"),
    2011: (_A.format(a=2011, b=2012), "https://web.archive.org/web/20180416140957id_/" + _OLD + "20112012-Solar-home-electricity-data-v2.zip"),
    2012: (_A.format(a=2012, b=2013), "https://web.archive.org/web/20180416140815id_/" + _OLD + "20122013-Solar-home-electricity-data-v2.zip"),
}
AEMO = "https://aemo.com.au/aemo/data/nem/priceanddemand/PRICE_AND_DEMAND_{ym}_NSW1.csv"
OPSD = "https://data.open-power-system-data.org/time_series/2020-10-06/time_series_60min_singleindex.csv"
# (lat, lon, start, end). Ausgrid homes map to one of the first three by postcode.
SITES = {
    "sydney": (-33.87, 151.21, "2010-06-30", "2013-07-01"),
    "central_coast": (-33.43, 151.34, "2010-06-30", "2013-07-01"),
    "hunter": (-32.93, 151.70, "2010-06-30", "2013-07-01"),
    "germany": (51.0, 10.3, "2018-09-30", "2020-10-01"),
    "belgium": (50.8, 4.5, "2018-09-30", "2020-10-01"),
}


def _open(url: str):
    return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60)


def _save(urls: tuple[str, ...], dest: Path, check=lambda p: None) -> str:
    if dest.exists():
        return f"skip {dest.name}"
    tmp = dest.with_suffix(dest.suffix + ".part")
    err: Exception | None = None
    for url in urls:
        for attempt in range(3):
            try:
                with _open(url) as r, open(tmp, "wb") as f:
                    while chunk := r.read(1 << 20):
                        f.write(chunk)
                check(tmp)
                tmp.replace(dest)
                return f"ok {dest.name} {dest.stat().st_size:,} bytes from {url.split('/')[2]}"
            except Exception as e:  # retry, then fall through to the mirror
                err = e
                time.sleep(1 + attempt)
    tmp.unlink(missing_ok=True)
    raise RuntimeError(f"{dest.name}: {err}")


def _zip_ok(p: Path) -> None:
    if zipfile.ZipFile(p).testzip():
        raise ValueError("corrupt zip")


def _opsd(dest: Path) -> str:
    """Fetch the header plus the most recent years in parallel ranges (the server throttles each
    connection), then keep only German and Belgian columns."""
    if dest.exists():
        return f"skip {dest.name}"

    def rng(lo: int, hi: int) -> bytes:
        for attempt in range(6):
            try:
                req = urllib.request.Request(OPSD, headers=UA | {"Range": f"bytes={lo}-{hi}"})
                with urllib.request.urlopen(req, timeout=60) as r:
                    data = r.read()
                if r.status == 206 and len(data) == hi - lo + 1:
                    return data
            except OSError:
                pass
            time.sleep(2 * (attempt + 1))
        raise RuntimeError(f"range {lo}-{hi} failed")

    size, start, step = 130_339_665, 72_000_000, 1_500_000
    head = next(csv.reader([rng(0, 60_000).split(b"\n", 1)[0].decode()]))
    spans = [(lo, min(lo + step, size) - 1) for lo in range(start, size, step)]
    with ThreadPoolExecutor(8) as ex:
        body = b"".join(ex.map(lambda s: rng(*s), spans))
    lines = body.split(b"\n")[1:]  # the first line is cut mid-row
    keep = [i for i, c in enumerate(head) if c == "utc_timestamp" or c.startswith(("DE_", "BE_"))]
    tmp = dest.with_suffix(".tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([head[i] for i in keep])
        for row in csv.reader(line.decode() for line in lines if line):
            if len(row) != len(head):
                raise RuntimeError("malformed OPSD row")
            w.writerow([row[i] for i in keep])
    tmp.replace(dest)
    return f"ok {dest.name} {dest.stat().st_size:,} bytes"


def main() -> int:
    RAW.mkdir(parents=True, exist_ok=True)
    jobs = [(_save, (u, RAW / f"ausgrid_{y}.zip", _zip_ok)) for y, u in AUSGRID.items()]
    months = [f"{y}{m:02d}" for y in range(2010, 2014) for m in range(1, 13) if 201006 <= y * 100 + m <= 201307]
    jobs += [(_save, ((AEMO.format(ym=ym),), RAW / f"aemo_{ym}.csv")) for ym in months]
    for name, (lat, lon, a, b) in SITES.items():
        url = (f"https://archive-api.open-meteo.com/v1/archive?latitude={lat}&longitude={lon}&start_date={a}&end_date={b}"
               "&hourly=temperature_2m,shortwave_radiation,cloud_cover&format=csv")
        jobs.append((_save, ((url,), RAW / f"weather_{name}.csv")))
    jobs.append((_opsd, (RAW / "opsd_de_be.csv",)))
    failed = 0
    with ThreadPoolExecutor(10) as ex:
        for fut in [ex.submit(fn, *args) for fn, args in jobs]:
            try:
                msg = fut.result()
                if "aemo" not in msg:
                    print(msg, flush=True)
            except Exception as e:
                failed += 1
                print("FAILED", e, flush=True)
    print(f"{len(jobs) - failed}/{len(jobs)} files ready")
    return int(failed > 0)


if __name__ == "__main__":
    sys.exit(main())
