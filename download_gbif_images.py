"""
Download GBIF herbarium images for a family or genus, optionally filtered by continent
and/or country code.

Builds and updates a specsin-compatible CSV metadata file with coordinates.
Skips images already downloaded; verifies and updates species names from GBIF.

Usage:
  python download_gbif_images.py --family Ebenaceae --continent AFRICA
  python download_gbif_images.py --genus Diospyros --continent ASIA
  python download_gbif_images.py --family Ebenaceae --continent AFRICA --exclude-countries MG
  python download_gbif_images.py --family Ebenaceae --countries ZA NG TZ KE
  python download_gbif_images.py --family Ebenaceae --output-dir /path/to/project/images --specsin /path/to/project/specsin.csv

GBIF continent codes:
  AFRICA, ASIA, EUROPE, NORTH_AMERICA, SOUTH_AMERICA, OCEANIA, ANTARCTICA

Country codes are ISO 3166-1 alpha-2 (e.g. MG=Madagascar, ZA=South Africa, NG=Nigeria).
--countries and --exclude-countries are mutually exclusive.
"""

import base64
import csv
import http.client
import io
import json
import os
import random
import re
import sys
import threading
import time
import argparse
import urllib.request
import urllib.error
import urllib.parse
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections.abc import Callable
from pathlib import Path

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None

GBIF_SEARCH_API    = "https://api.gbif.org/v1/occurrence/search"
GBIF_SPECIES_MATCH = "https://api.gbif.org/v1/species/match"
GBIF_DOWNLOAD_API  = "https://api.gbif.org/v1/occurrence/download/request"
GBIF_DOWNLOAD_INFO = "https://api.gbif.org/v1/occurrence/download/{key}"
HEADERS = {"User-Agent": "HerbariumImageDownloader/1.0 (research)"}

# ── Per-host circuit breaker ────────────────────────────────────────────────
# A single degraded image server (common in the afternoon when European
# herbaria are busy) used to stall workers: every URL cost up to timeout ×
# retries (~90 s) before giving up, and with N workers all hitting the same
# dead host the whole download crawled. We track consecutive failures per host
# and, once a host trips the threshold, serve its URLs a short timeout and no
# retries — so a dead provider fails fast (~5 s) instead of blocking a worker.
# A single success resets the host, so a briefly-flaky host recovers on its own.
IMG_TIMEOUT = 20            # normal per-request timeout (herbarium thumbnails are small)
IMG_RETRIES = 2            # normal attempts per URL before giving up
_HOST_FAIL_THRESHOLD = 8   # consecutive failures before a host is "degraded"
_DEGRADED_TIMEOUT = 5      # quick give-up timeout for a known-bad host
_host_fails: dict[str, int] = {}
_host_lock = threading.Lock()

# ── Dead-host detection (permanent refusals) ────────────────────────────────
# Distinct from the transient breaker above. Some providers refuse *every*
# image to an automated client: mediaphoto.mnhn.fr (Paris, ~13% of Rubiaceae
# specimen images) sits behind a Cloudflare managed challenge and answers 403
# to any request without a JS challenge solve. Each 403 is cheap on its own,
# but 14k of them is 14k pointless round-trips and 14k bogus hasfile=False
# rows.
#
# A 403/404 on a *healthy* host is a normal dead link, so we must not block on
# those. The signal is a host that has produced many permanent refusals and
# has never once served an image. One success exonerates a host for the rest
# of the run, so a provider with a high dud rate is never blocked.
_HOST_PERM_THRESHOLD = 25          # permanent refusals before a host is dead
_host_perm_fails: dict[str, int] = {}
_host_ok: set[str] = set()         # hosts that have served >= 1 image
_host_blocked: dict[str, int] = {}  # host -> refusals when it was blocked

# ── Cooldown for hosts that stop answering ─────────────────────────────────
# The degraded state above only makes failure *cheaper* (5 s, one try); it
# never stops. When a provider firewalls us — images.mobot.org blackholed this
# project's pod at the TCP level after ~4.5k downloads, every port, every MO
# hostname — that is still 5 s burned per URL, times thousands.
#
# So once a host has failed _HOST_FAIL_THRESHOLD times in a row, stop asking
# for a while. Each successive cooldown doubles, capped, and one success
# anywhere in the cycle clears it. That bounds the waste on a host that has
# banned us to a handful of probes, while a host having a two-minute wobble
# recovers on its own. It also stops us hammering a server that has, quite
# explicitly, asked us to go away.
_COOLDOWN_BASE = 60.0        # seconds, first cooldown
_COOLDOWN_MAX = 1800.0       # 30 min ceiling
_host_cooldown: dict[str, float] = {}   # host -> epoch when we may retry
_host_backoff: dict[str, float] = {}    # host -> current cooldown length

# ── Per-host politeness ────────────────────────────────────────────────────
# --workers is a *global* pool, so N workers could all land on one provider at
# once. That is how images.mobot.org came to firewall this project's pod: 16
# concurrent connections, thousands of requests, one IP. Cap in-flight requests
# per host instead. Traffic spreads across ~46 hosts in a typical family, so a
# small per-host cap costs almost nothing in aggregate throughput while keeping
# us well inside what any single herbarium would consider reasonable.
#
# Bound the semaphore table: hosts are drawn from GBIF media URLs, so the key
# space is small (tens), but a bad DwC-A could in principle blow it up.
PER_HOST_CONCURRENCY = 4
HOST_CONCURRENCY: dict[str, int] = {}   # per-host overrides (--host-workers), e.g. a CDN
_host_sems: dict[str, threading.Semaphore] = {}


def _host_semaphore(host: str) -> threading.Semaphore:
    """Get (or create) the in-flight limiter for ``host``. Never blocks."""
    with _host_lock:
        sem = _host_sems.get(host)
        if sem is None:
            sem = threading.Semaphore(HOST_CONCURRENCY.get(host.lower(), PER_HOST_CONCURRENCY))
            _host_sems[host] = sem
        return sem


# ── Per-host pacing ────────────────────────────────────────────────────────
# The concurrency cap alone is not politeness: two connections to a fast host
# still pulled ~2.6 images/s from medialib.naturalis.nl, which answered with
# 403 for everything after ~390 images. Space the *starts* of requests to any
# one host by a random 1–2 s instead. Hosts are still fetched in parallel (and
# main() interleaves them), so the cost is bounded by the largest single host,
# not by the size of the download. --per-host-delay 0 turns pacing off.
PER_HOST_DELAY: tuple[float, float] = (1.0, 2.0)
# Per-host overrides (--host-delay), for big providers known to take more, e.g.
# a CDN. Unlisted hosts keep PER_HOST_DELAY. A host that starts refusing is
# still backed off by the rate-limit handling below, whatever its pace.
HOST_DELAYS: dict[str, tuple[float, float]] = {}
_host_next: dict[str, float] = {}   # host -> earliest time of its next request


def _host_pace(host: str) -> None:
    """Sleep until this host's next request slot. Slots are handed out under
    the lock, so concurrent workers queue up one gap apart instead of all
    waking together."""
    lo, hi = HOST_DELAYS.get(host.lower(), PER_HOST_DELAY)
    if hi <= 0 or not host:
        return
    with _host_lock:
        now = time.time()
        slot = max(now, _host_next.get(host, 0.0))
        _host_next[host] = slot + random.uniform(lo, hi)
    if slot > now:
        time.sleep(slot - now)


# ── Rate-limit refusals ────────────────────────────────────────────────────
# A 403 on a host that has already served images is usually one restricted
# image — but a run of them, or any 429, is the host telling us to slow down.
# Before this, such a host was never backed off (403 counted as a dead link,
# and one earlier success exonerated the host for good), so a rate-limited
# provider was sent thousands more requests, which also keeps a block alive.
# Now: _RATE_REFUSALS refusals in a row put the host in cooldown (Retry-After
# if the server sent one), each further cooldown doubles, and after
# _RATE_GIVE_UP cooldowns with no image served in between the host is skipped
# for the rest of the run and reported, so its records can be retried later.
_RATE_REFUSALS = 5
_RATE_COOLDOWN_BASE = 300.0
_RATE_GIVE_UP = 4
_host_refusals: dict[str, int] = {}       # consecutive 403/429 since last success
_host_rate_cycles: dict[str, int] = {}    # cooldowns since last success
_host_rate_limited: dict[str, int] = {}   # hosts given up on -> cooldowns taken


def _note_rate_refusal(host: str, code: int, retry_after: str | None) -> None:
    if not host:
        return
    msg = ""
    with _host_lock:
        n = _host_refusals.get(host, 0) + 1
        _host_refusals[host] = n
        if (code == 429 or n >= _RATE_REFUSALS) and host not in _host_cooldown:
            cycles = _host_rate_cycles.get(host, 0) + 1
            _host_rate_cycles[host] = cycles
            if cycles > _RATE_GIVE_UP:
                _host_rate_limited[host] = cycles - 1
                _host_blocked.setdefault(host, n)
                msg = (f"  ⨯ {host}: still refusing (HTTP {code}) after "
                       f"{cycles - 1} back-offs — skipping it for the rest of the "
                       f"run. Retry its records later, more slowly.")
            else:
                back = min(_host_backoff.get(host, 0.0) * 2 or _RATE_COOLDOWN_BASE,
                           _COOLDOWN_MAX)
                try:
                    back = max(back, min(float(retry_after), 6 * 3600.0))
                except (TypeError, ValueError):
                    pass
                _host_backoff[host] = back
                _host_cooldown[host] = time.time() + back
                _host_refusals[host] = 0
                msg = (f"  ⏸ {host}: refusing requests (HTTP {code}) — "
                       f"backing off {back / 60:.0f} min.")
    if msg:
        (tqdm.write if tqdm else print)(msg)


def rate_limited_hosts() -> dict[str, int]:
    """Hosts abandoned this run because they kept refusing after back-offs."""
    with _host_lock:
        return dict(_host_rate_limited)


def _host_of(url: str) -> str:
    try:
        return urllib.parse.urlparse(url).netloc
    except Exception:
        return ""


def _host_degraded(host: str) -> bool:
    with _host_lock:
        return _host_fails.get(host, 0) >= _HOST_FAIL_THRESHOLD


def _host_is_blocked(host: str) -> bool:
    """True when the host has proven it will refuse everything. Callers skip
    the request entirely — no socket, no timeout, no retry."""
    with _host_lock:
        return host in _host_blocked


def _note_permanent_refusal(host: str) -> bool:
    """Record a 403/404-class refusal. Returns True the moment the host
    crosses the threshold, so the caller can log it exactly once."""
    if not host:
        return False
    with _host_lock:
        if host in _host_ok or host in _host_blocked:
            return False
        n = _host_perm_fails.get(host, 0) + 1
        _host_perm_fails[host] = n
        if n >= _HOST_PERM_THRESHOLD:
            _host_blocked[host] = n
            return True
        return False


def blocked_hosts() -> dict[str, int]:
    """Snapshot of hosts abandoned this run, for the end-of-run summary."""
    with _host_lock:
        return dict(_host_blocked)


def _host_cooling(host: str) -> bool:
    """True while a host is in its back-off window. Callers skip it entirely."""
    with _host_lock:
        until = _host_cooldown.get(host)
        if until is None:
            return False
        if time.time() < until:
            return True
        # Window elapsed — let exactly one request through to probe the host.
        # If it fails, _note_host re-arms with a doubled cooldown.
        del _host_cooldown[host]
        return False


def cooling_hosts() -> dict[str, float]:
    """Snapshot of hosts in cooldown and their current back-off, for reporting."""
    with _host_lock:
        return {h: _host_backoff.get(h, 0.0) for h in _host_cooldown}


def _note_host(host: str, ok: bool) -> None:
    """Record a connection outcome for host health. Only call for transient
    (timeout / connection) results — not permanent per-image HTTP errors."""
    if not host:
        return
    now = time.time()
    entered = 0.0
    with _host_lock:
        if ok:
            _host_fails[host] = 0
            # A single served image proves the host is alive and talking to
            # us; it can never be blocked as dead afterwards.
            _host_ok.add(host)
            _host_perm_fails.pop(host, None)
            _host_refusals.pop(host, None)
            _host_rate_cycles.pop(host, None)
            _host_cooldown.pop(host, None)
            _host_backoff.pop(host, None)
        else:
            n = _host_fails.get(host, 0) + 1
            _host_fails[host] = n
            # Arm at most once per cooldown cycle. Workers already in flight
            # when the window opens will land here too; without this guard each
            # one would double the backoff and re-log, so a brief wobble on a
            # healthy host would jump straight to the 30-minute ceiling.
            if n >= _HOST_FAIL_THRESHOLD and host not in _host_cooldown:
                # Double the previous cooldown; a probe that fails again lands
                # here with the counter still above the threshold.
                back = min(_host_backoff.get(host, 0.0) * 2 or _COOLDOWN_BASE,
                           _COOLDOWN_MAX)
                _host_backoff[host] = back
                _host_cooldown[host] = now + back
                entered = back
    if entered:
        msg = (f"  ⏸ {host}: {_HOST_FAIL_THRESHOLD}+ consecutive connection "
               f"failures — backing off {entered / 60:.0f} min.")
        (tqdm.write if tqdm else print)(msg)
PAGE_SIZE = 300  # GBIF max per request
GBIF_MAX_OFFSET = 100_000  # GBIF hard cap on paged results

SPECSIN_COLS = [
    "catalogNumber", "species", "verbatimName", "family", "genus",
    "institutionID", "institutionCode", "countryCode",
    "decimalLatitude", "decimalLongitude", "coordinateUncertaintyInMeters",
    "gbifID", "image_url",
    "indet", "fname", "hasfile", "sparse", "outlier", "invalid",
    "tissue_frac", "low_material",
]

VALID_CONTINENTS = {
    "AFRICA", "ASIA", "EUROPE", "NORTH_AMERICA",
    "SOUTH_AMERICA", "OCEANIA", "ANTARCTICA",
}


# ---------------------------------------------------------------------------
# GBIF helpers
# ---------------------------------------------------------------------------

def gbif_get(url: str, retries: int = 5) -> dict:
    """HTTP GET a GBIF API URL, with retries on transient errors."""
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=60) as resp:
                return json.loads(resp.read())
        except (urllib.error.URLError, OSError, json.JSONDecodeError) as exc:
            if attempt < retries - 1:
                wait = 2 ** attempt
                print(f"\n  GBIF request failed (attempt {attempt+1}/{retries}), retrying in {wait}s: {exc}")
                time.sleep(wait)
            else:
                raise RuntimeError(f"GBIF request failed after {retries} attempts: {url}") from exc


def search_occurrences(
    family: str | None,
    genus: str | None,
    continent: str | None,
    countries: list[str] | None = None,
    exclude_countries: list[str] | None = None,
    basis_of_record: str | None = "PRESERVED_SPECIMEN",
) -> list[dict]:
    """
    Page through the GBIF occurrence search API and return all records that
    have at least one StillImage.  Results come directly from the search
    response (no per-record API calls needed for media URLs).

    country filtering is done client-side so that --exclude-countries works
    cleanly alongside a continent filter.
    """
    params: dict = {"mediaType": "StillImage", "limit": PAGE_SIZE, "offset": 0}
    if basis_of_record:
        params["basisOfRecord"] = basis_of_record
    # GBIF's occurrence-search API has NO `family`/`genus` name parameter —
    # passing them is silently ignored, so the query degenerates to "every
    # occurrence" and paging balloons to the 100k offset cap. Resolve the name
    # to a numeric taxonKey (which matches the taxon AND all its descendants)
    # and filter on that instead. Genus is more specific, so it wins if both
    # are given.
    if genus:
        params["taxonKey"] = gbif_taxon_key(genus, "GENUS")
    elif family:
        params["taxonKey"] = gbif_taxon_key(family, "FAMILY")
    if continent:
        params["continent"] = continent

    taxon_label = family or genus
    cont_label = continent or "all continents"
    print(f"Querying GBIF: {taxon_label} / {cont_label} (mediaType=StillImage)...")

    include_set = {c.upper() for c in countries} if countries else None
    exclude_set = {c.upper() for c in exclude_countries} if exclude_countries else None
    if include_set:
        print(f"  Keeping countries: {', '.join(sorted(include_set))}")
    if exclude_set:
        print(f"  Excluding countries: {', '.join(sorted(exclude_set))}")

    all_results: list[dict] = []
    while True:
        url = GBIF_SEARCH_API + "?" + urllib.parse.urlencode(params)
        data = gbif_get(url)
        results = data.get("results", [])

        for r in results:
            cc = (r.get("countryCode") or "").upper()
            if include_set is not None and cc not in include_set:
                continue
            if exclude_set is not None and cc in exclude_set:
                continue
            all_results.append(r)

        total = data.get("count", 0)
        print(f"  Fetched page offset={params['offset']} — kept {len(all_results)} so far...",
              end="\r", flush=True)

        if data.get("endOfRecords", True):
            break
        params["offset"] += PAGE_SIZE
        if params["offset"] >= GBIF_MAX_OFFSET:
            print(f"\n  WARNING: Hit GBIF {GBIF_MAX_OFFSET:,} record limit — results truncated.")
            break

    print(f"\n  Found {len(all_results)} occurrence records with images after country filter.")
    return all_results


# ---------------------------------------------------------------------------
# DwC-A ZIP loader  (alternative to search API)
# ---------------------------------------------------------------------------

def load_dwca(
    dwca_path: Path,
    family: str | None = None,
    genus: str | None = None,
    continent: str | None = None,
    countries: list[str] | None = None,
    exclude_countries: list[str] | None = None,
    basis_of_record: str | None = "PRESERVED_SPECIMEN",
) -> list[dict]:
    # GBIF occurrence.txt can have fields larger than the default 128 KB limit
    csv.field_size_limit(sys.maxsize)
    """
    Parse a locally saved GBIF Darwin Core Archive ZIP and return records in
    the same format as search_occurrences(), so the rest of the pipeline is
    unchanged.

    The ZIP must contain:
      occurrence.txt  — tab-separated occurrences (standard GBIF download)
      multimedia.txt  — tab-separated image URLs (type / identifier / gbifID)

    Filters (family, genus, continent, countries, exclude_countries) are all
    applied client-side, so you can use a broad DwC-A (e.g. whole family) and
    still filter to a subset here.
    """
    include_set  = {c.upper() for c in countries}         if countries         else None
    exclude_set  = {c.upper() for c in exclude_countries} if exclude_countries else None

    print(f"Reading DwC-A: {dwca_path}")

    with zipfile.ZipFile(dwca_path) as zf:
        names = zf.namelist()

        # Locate files — GBIF names them consistently but allow variations
        def find(keyword):
            return next((n for n in names if keyword in n.lower()), None)

        occ_file   = find("occurrence")
        media_file = find("multimedia")

        if not occ_file:
            raise FileNotFoundError(f"No occurrence file found in {dwca_path}. Contents: {names}")

        # Build gbifID → [image_url, ...] from multimedia.txt
        media_map: dict[str, list[str]] = {}
        if media_file:
            print(f"  Parsing {media_file}...")
            with zf.open(media_file) as raw:
                reader = csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8"), delimiter="\t")
                for row in reader:
                    if row.get("type") != "StillImage":
                        continue
                    url = row.get("identifier", "").strip()
                    if not url:
                        continue
                    gid = (row.get("gbifID") or row.get("coreid") or row.get("id") or "").strip()
                    if gid:
                        media_map.setdefault(gid, []).append(url)
            print(f"  {len(media_map):,} occurrences have StillImage media")
        else:
            print("  WARNING: no multimedia.txt found — no image URLs available")

        # Parse occurrences and apply filters
        print(f"  Parsing {occ_file}...")
        records: list[dict] = []
        no_media = no_family = no_genus = no_basis = no_geo = 0
        basis_filter = basis_of_record.strip() if basis_of_record else ""
        with zf.open(occ_file) as raw:
            reader = csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8"), delimiter="\t")
            for row in reader:
                gid = row.get("gbifID", "").strip()
                urls = media_map.get(gid, [])
                if not urls:
                    no_media += 1
                    continue

                # Taxon filter
                if family and row.get("family", "").lower() != family.lower():
                    no_family += 1
                    continue
                if genus and row.get("genus", "").lower() != genus.lower():
                    no_genus += 1
                    continue

                # Basis of record filter
                if basis_filter and row.get("basisOfRecord", "").upper() != basis_filter.upper():
                    no_basis += 1
                    continue

                # Geography filters
                cc = (row.get("countryCode") or "").upper()
                if continent and row.get("continent", "").upper().replace(" ", "_") != continent.upper():
                    no_geo += 1
                    continue
                if include_set is not None and cc not in include_set:
                    no_geo += 1
                    continue
                if exclude_set is not None and cc in exclude_set:
                    no_geo += 1
                    continue

                records.append({
                    "key":             gid,
                    "species":         row.get("species", ""),
                    "genus":           row.get("genus", ""),
                    "family":          row.get("family", ""),
                    "catalogNumber":   row.get("catalogNumber", ""),
                    "countryCode":     row.get("countryCode", ""),
                    "continent":       row.get("continent", ""),
                    "decimalLatitude":  row.get("decimalLatitude", ""),
                    "decimalLongitude": row.get("decimalLongitude", ""),
                    "coordinateUncertaintyInMeters": row.get("coordinateUncertaintyInMeters", ""),
                    "publishingOrgKey": row.get("publishingOrgKey", ""),
                    "institutionCode":  row.get("institutionCode", ""),
                    "media": [{"type": "StillImage", "identifier": u} for u in urls],
                })

        basis_label = f"not {basis_filter}" if basis_filter else "not PRESERVED_SPECIMEN (disabled)"
        print(f"  {len(records):,} kept — "
              f"no media: {no_media:,}, "
              f"wrong family: {no_family:,}, "
              f"wrong genus: {no_genus:,}, "
              f"{basis_label}: {no_basis:,}, "
              f"wrong geography: {no_geo:,}")
    return records


# ---------------------------------------------------------------------------
# Filename / row helpers
# ---------------------------------------------------------------------------

def safe_name(s: str) -> str:
    """Return a filesystem-safe version of s (spaces → underscores)."""
    return s.strip().replace(" ", "_").replace("/", "_")


def make_fname(family: str, verbatim_name: str, catalog: str, suffix: str = "") -> str:
    """Build the canonical image filename matching the existing naming convention."""
    return f"{safe_name(family)}_{safe_name(verbatim_name)}_{safe_name(catalog)}{suffix}.jpg"


def get_image_urls(record: dict) -> list[str]:
    """Extract StillImage URLs from a GBIF occurrence record's media list."""
    return [
        m["identifier"]
        for m in record.get("media", [])
        if m.get("type") == "StillImage" and m.get("identifier")
    ]


def record_to_row(record: dict, fname: str, hasfile: bool, image_url: str = "") -> dict:
    """Convert a GBIF occurrence dict to a specsin-compatible row dict."""
    species = (record.get("species") or "").strip()
    genus   = (record.get("genus")   or "").strip()
    family  = (record.get("family")  or "").strip()
    indet   = not bool(species)
    verbatim_name = species if species else f"{genus}_indet"

    return {
        "catalogNumber": record.get("catalogNumber", ""),
        "species":        species,
        "verbatimName":   safe_name(verbatim_name),
        "family":         family,
        "genus":          genus,
        "institutionID":  record.get("publishingOrgKey", ""),
        "institutionCode": record.get("institutionCode", ""),
        "countryCode":    record.get("countryCode", ""),
        "decimalLatitude":  record.get("decimalLatitude", ""),
        "decimalLongitude": record.get("decimalLongitude", ""),
        "coordinateUncertaintyInMeters": record.get("coordinateUncertaintyInMeters", ""),
        "gbifID":   str(record.get("key", "")),
        "image_url": image_url,
        "indet":    indet,
        "fname":    fname,
        "hasfile":  hasfile,
        "sparse":   False,   # computed after all records are processed
        "outlier":  False,
        "invalid":  False,
    }


# ---------------------------------------------------------------------------
# IIIF resolution upgrade
# ---------------------------------------------------------------------------

# Matches a standard IIIF Image API v2/v3 request URL.
# Structure after the identifier: /{region}/{size}/{rotation}/{quality}.{format}
# The base+identifier group is lazy so it stops at the first plausible region.
_IIIF_PARAMS_RE = re.compile(
    r'^(https?://.+?)'                                       # base URL + identifier (lazy)
    r'/(full|square|\d+,\d+,\d+,\d+|pct:[\d.,]+)'          # region
    r'/(max|full|\^?!?\d+,\d*|\^?!?\d*,\d+|pct:[\d.]+)'   # size
    r'/(!?\d+(?:\.\d+)?)'                                   # rotation
    r'/(default|color|gr[ae]y|bitonal)'                     # quality
    r'\.(jpe?g|tiff?|png|gif|jp2|webp)$',                  # format
    re.IGNORECASE,
)


def _record_key(rec: dict) -> str:
    """Stable identity for a record, for deterministic ordering."""
    return str(rec.get("gbifID") or rec.get("key") or rec.get("catalogNumber") or "")


def herbarium_of(rec: dict) -> str:
    """The herbarium a record belongs to, for balanced sampling: its
    institutionCode, else the host serving its image."""
    code = (rec.get("institutionCode") or "").strip().upper()
    if code:
        return code
    urls = get_image_urls(rec)
    return _host_of(urls[0]) if urls else ""


def balanced_sample(recs: list[dict], k: int, taxon: str, seed: int,
                    group: Callable[[dict], str],
                    prefer: Callable[[dict], bool] | None = None) -> list[dict]:
    """Pick ``k`` of ``recs`` spread evenly across ``group`` (the herbarium).

    A plain random draw copies GBIF's own imbalance: a species whose sheets are
    80% from one herbarium is sampled 80% from it, and the model can then learn
    the herbarium (mount paper, labels, scanner) in place of the plant — on
    Diospyros the herbarium was predictable from the image embedding 93% of the
    time. So take one sheet from each herbarium in turn until the cap is met:
    small herbaria contribute everything they have, large ones are truncated.
    It also spreads the downloads across image hosts.

    Deterministic like stable_sample: herbaria are visited in a seeded order and
    each one's sheets are in a seeded order, so every run picks the same set.
    Within a herbarium, sheets already on disk (``prefer``) go first, which
    turns a resume into a skip without changing an unbiased first draw — a
    partly downloaded selection is always a prefix of each herbarium's order.
    """
    if len(recs) <= k:
        return recs
    groups: dict[str, list[dict]] = {}
    for r in sorted(recs, key=_record_key):
        groups.setdefault(group(r), []).append(r)
    names = sorted(groups)
    random.Random(f"{seed}:{taxon}:herbaria").shuffle(names)
    for g in names:
        random.Random(f"{seed}:{taxon}:{g}").shuffle(groups[g])
        if prefer is not None:
            groups[g].sort(key=lambda r: not prefer(r))   # stable: on-disk first
    picked: list[dict] = []
    depth = 0
    while len(picked) < k:
        for g in names:
            if depth < len(groups[g]):
                picked.append(groups[g][depth])
                if len(picked) == k:
                    break
        depth += 1
    return picked


def stable_sample(recs: list[dict], k: int, taxon: str, seed: int,
                  prefer: Callable[[dict], bool] | None = None,
                  group: Callable[[dict], str] | None = None) -> list[dict]:
    """Pick ``k`` of ``recs`` — the same ``k`` on every run.

    ``random.sample`` was previously called on the unseeded global RNG, so
    ``--max-per-species 80`` chose a *different* 80 specimens each time. Any
    resumed download therefore re-rolled the selection: the images already on
    disk were no longer in the sample, so it fetched a fresh set instead of
    skipping, and repeated restarts accumulated far more than the cap per
    species while never converging.

    Seed per taxon (not globally) so a taxon's selection is independent of how
    many other taxa exist or what order they arrive in, and sort first because
    ``sample`` output depends on input order.

    ``prefer`` (records whose image is already on disk) are taken first. The
    picks are arbitrary anyway, so choosing the ones we already have turns a
    resume into a skip instead of a re-download. When more records are
    preferred than the cap allows, the choice among them is still deterministic.
    """
    if len(recs) <= k:
        return recs
    if group is not None:
        return balanced_sample(recs, k, taxon, seed, group, prefer)
    ordered = sorted(recs, key=_record_key)
    if prefer is None:
        return random.Random(f"{seed}:{taxon}").sample(ordered, k)

    have = [r for r in ordered if prefer(r)]
    if not have:
        # Nothing downloaded yet — draw the canonical sample, so a fresh run on
        # any machine picks exactly what a plain (unbiased) run would.
        return random.Random(f"{seed}:{taxon}").sample(ordered, k)
    if len(have) >= k:
        return random.Random(f"{seed}:{taxon}").sample(have, k)
    rest = [r for r in ordered if not prefer(r)]
    need = min(k - len(have), len(rest))
    return have + random.Random(f"{seed}:{taxon}:fill").sample(rest, need)


def local_image_predicate(out_dir: Path) -> Callable[[dict], bool]:
    """Predicate: does this record's first image already sit in ``out_dir``?

    Names are scanned once (one listdir, not one stat per record) because the
    caps run over every record in the archive.
    """
    try:
        existing = {e.name for e in os.scandir(out_dir) if e.is_file()}
    except (FileNotFoundError, NotADirectoryError):
        existing = set()

    def _has_local(rec: dict) -> bool:
        urls = get_image_urls(rec)
        if not urls:
            return False
        species = (rec.get("species") or "").strip()
        genus = (rec.get("genus") or "").strip()
        verbatim = species if species else f"{genus}_indet"
        suffix = "_0" if len(urls) > 1 else ""
        return make_fname(rec.get("family", ""), verbatim,
                          rec.get("catalogNumber", ""), suffix) in existing

    return _has_local


def _iiif_upgrade(url: str, iiif_size: str) -> list[str]:
    """
    If url is an IIIF Image API request, return candidate URLs to try for the
    requested size, in order of preference, followed by the original URL as
    fallback.  Returns [] if the URL doesn't look like an IIIF image request.

    iiif_size: "max" | "full" | a pixel count like "2048" (→ "!2048,2048")
    """
    low = url.lower()
    if "/iiif/" not in low and "/iiif2/" not in low and "/iiif3/" not in low:
        return []
    m = _IIIF_PARAMS_RE.match(url)
    if not m:
        return []
    base, region, size, rotation, quality, ext = m.groups()

    # Resolve requested size string to IIIF size tokens
    if iiif_size.lower() in ("max", "full"):
        target_sizes = ["max", "full"]   # try v3 then v2
    else:
        px = iiif_size.strip().rstrip("px")
        target_sizes = [f"!{px},{px}", "max", "full"]

    candidates = []
    for s in target_sizes:
        candidate = f"{base}/{region}/{s}/{rotation}/{quality}.{ext}"
        if candidate != url and candidate not in candidates:
            candidates.append(candidate)
    return candidates


# ---------------------------------------------------------------------------
# Download worker
# ---------------------------------------------------------------------------

def _fetch_bytes(url: str, retries: int = IMG_RETRIES) -> bytes | None:
    """Fetch URL, retrying on transient errors and truncation. Returns None on any failure.

    A host that has already failed repeatedly (see the circuit breaker above)
    is served a single short-timeout attempt so one dead server can't stall a
    worker for ~90 s per URL.
    """
    host = _host_of(url)
    if _host_is_blocked(host):
        return None  # host refuses everything — don't even open a socket
    if _host_cooling(host):
        return None  # host stopped answering — leave it alone for now
    if _host_degraded(host):
        retries = 1
        timeout = _DEGRADED_TIMEOUT
    else:
        timeout = IMG_TIMEOUT
    sem = _host_semaphore(host)
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            # Hold the per-host slot only for the connection itself. The retry
            # sleeps below sit outside it, so a backing-off worker never parks
            # on a slot another host's URL could be using.
            _host_pace(host)
            with sem:
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    data = resp.read()
                    content_length = resp.headers.get("Content-Length")
            # Check for truncated response — some servers silently cut off
            if content_length is not None:
                expected = int(content_length)
                actual = len(data)
                if actual < expected:
                    if attempt < retries - 1:
                        time.sleep(2 ** attempt)
                        continue
                    return None
            _note_host(host, True)   # a real response — host is healthy
            return data
        except urllib.error.HTTPError as exc:
            if exc.code == 429 or (exc.code == 403 and host in _host_ok):
                # The host has served us before and is now refusing: treat as
                # a rate limit. No retry — asking again at once is the problem.
                _note_rate_refusal(host, exc.code, exc.headers.get("Retry-After"))
                return None
            if exc.code in (400, 403, 404, 410, 501):
                # Permanent for this image. Normally a dead link and no signal
                # about the host — but a host that only ever refuses, and has
                # never served an image, is not worth asking again.
                if _note_permanent_refusal(host):
                    msg = (f"  ⨯ {host}: {_HOST_PERM_THRESHOLD} refusals and no "
                           f"successes — skipping this host for the rest of the "
                           f"run (HTTP {exc.code}).")
                    (tqdm.write if tqdm else print)(msg)
                return None
            if attempt < retries - 1:
                time.sleep(2 ** attempt)
            else:
                return None
        except (urllib.error.URLError, OSError, http.client.IncompleteRead):
            # Timeout / connection failure — the signal the circuit breaker uses.
            if attempt < retries - 1:
                time.sleep(2 ** attempt)
            else:
                _note_host(host, False)
                return None
    return None


def download_image(img_url: str, dest: Path, max_size: int | None = None,
                   iiif_size: str | None = None, retries: int = IMG_RETRIES) -> bool:
    """
    Download a single image to dest, optionally resizing so the longer side <= max_size.
    If iiif_size is set (e.g. "2048" or "max"), attempts IIIF size-upgrade variants
    before falling back to the original URL. Returns True on success. Skips if exists.
    """
    if dest.exists():
        return True
    # If a previous filter run classified this image as non-herbarium and
    # moved it to live/ or rejected/, treat it as already-handled — don't
    # re-download. Otherwise the re-download recreates the file at root,
    # verify_specsin --restore flips hasfile back to True, and the
    # rejected image leaks into identify / Review.
    for sub in ("live", "rejected"):
        if (dest.parent / sub / dest.name).is_file():
            return True

    candidates = (_iiif_upgrade(img_url, iiif_size) if iiif_size else []) + [img_url]

    data = None
    used_url = img_url
    for url in candidates:
        data = _fetch_bytes(url, retries)
        if data is not None:
            used_url = url
            break

    if data is None:
        (tqdm.write if tqdm else print)(f"  FAILED {dest.name}")
        return False

    try:
        if max_size:
            from PIL import Image
            img = Image.open(io.BytesIO(data)).convert("RGB")
            if max(img.size) > max_size:
                img.thumbnail((max_size, max_size), Image.LANCZOS)
            img.save(dest, format="JPEG", quality=90)
        else:
            dest.write_bytes(data)
            # Validate the image can be decoded even when not resizing
            from PIL import Image
            Image.open(dest).verify()
        if iiif_size and used_url != img_url:
            (tqdm.write if tqdm else print)(f"  [IIIF↑] {dest.name}")
        return True
    except Exception as exc:
        # Remove any partial/truncated file
        if dest.exists():
            dest.unlink()
        (tqdm.write if tqdm else print)(f"  FAILED {dest.name}: {exc}")
        return False


def process_record(record: dict, out_dir: Path, max_size: int | None = None,
                   iiif_size: str | None = None) -> tuple[dict, str, int, int]:
    """
    Download images for one GBIF occurrence record.

    Returns:
        (specsin_row, catalog_number, n_newly_downloaded, n_failed)

    Images that already exist on disk are counted as present (not re-downloaded).
    The returned specsin_row always reflects current GBIF species data.
    """
    catalog = record.get("catalogNumber", "")
    species = (record.get("species") or "").strip()
    genus   = (record.get("genus")   or "").strip()
    family  = (record.get("family")  or "").strip()
    verbatim_name = species if species else f"{genus}_indet"

    urls = get_image_urls(record)
    downloaded = failed = 0
    present_fnames: list[str] = []
    present_urls: list[str] = []

    for i, url in enumerate(urls):
        suffix = f"_{i}" if len(urls) > 1 else ""
        fname  = make_fname(family, verbatim_name, catalog, suffix)
        dest   = out_dir / fname

        already_existed = dest.exists()
        ok = download_image(url, dest, max_size=max_size, iiif_size=iiif_size)

        if ok:
            present_fnames.append(fname)
            present_urls.append(url)
            if not already_existed:
                downloaded += 1
        else:
            failed += 1

    if not urls:
        failed = 1

    primary_fname = present_fnames[0] if present_fnames else make_fname(family, verbatim_name, catalog)
    primary_url   = present_urls[0]   if present_urls   else (urls[0] if urls else "")
    row = record_to_row(record, primary_fname, bool(present_fnames), image_url=primary_url)
    return row, catalog, downloaded, failed


# ---------------------------------------------------------------------------
# specsin CSV I/O
# ---------------------------------------------------------------------------

def load_specsin(path: Path) -> dict[str, dict]:
    """Load an existing specsin CSV as {catalogNumber: row_dict}."""
    if not path.exists():
        return {}
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        return {row["catalogNumber"]: row for row in reader}


def specsin_to_records(path: Path) -> list[dict]:
    """Load a specsin CSV and convert rows to GBIF-like record dicts for downloading.

    Each record carries a ``_hasfile_prev`` flag echoing the input row's
    ``hasfile`` column ("True" / "False" / ""). main() uses this to skip
    rows that previously failed when ``--skip-failed`` is set, since
    re-attempting them on every run is the dominant cost on big specsins.
    """
    records: list[dict] = []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            url = (row.get("image_url") or "").strip()
            records.append({
                "key":             (row.get("gbifID") or "").strip(),
                "catalogNumber":   (row.get("catalogNumber") or "").strip(),
                "species":         (row.get("species") or "").strip(),
                "genus":           (row.get("genus") or "").strip(),
                "family":          (row.get("family") or "").strip(),
                "countryCode":     (row.get("countryCode") or "").strip(),
                "decimalLatitude":  (row.get("decimalLatitude") or "").strip(),
                "decimalLongitude": (row.get("decimalLongitude") or "").strip(),
                "coordinateUncertaintyInMeters": (row.get("coordinateUncertaintyInMeters") or "").strip(),
                "publishingOrgKey": (row.get("institutionID") or "").strip(),
                "institutionCode":  (row.get("institutionCode") or "").strip(),
                "media": [{"type": "StillImage", "identifier": url}] if url else [],
                "_hasfile_prev":   (row.get("hasfile") or "").strip().lower(),
            })
    return records


def save_specsin(path: Path, rows: dict[str, dict]) -> None:
    """Compute sparse flag and write specsin CSV."""
    # sparse: species with fewer than 5 images on disk
    species_counts: Counter = Counter(
        r["species"]
        for r in rows.values()
        if str(r.get("hasfile", "")).lower() in ("true", "1") and r.get("species")
    )

    # Write to a temp file then atomically rename, so a periodic checkpoint
    # interrupted mid-write can't leave a truncated / corrupt specsin.csv.
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=SPECSIN_COLS, extrasaction="ignore")
        writer.writeheader()
        for row in rows.values():
            sp = row.get("species", "")
            row["sparse"] = species_counts.get(sp, 0) < 5
            writer.writerow(row)
    os.replace(tmp, path)

    n_species = sum(1 for sp, cnt in species_counts.items() if cnt >= 5)
    print(f"Saved {len(rows)} records ({n_species} non-sparse species) to {path}")


# ---------------------------------------------------------------------------
# GBIF asynchronous bulk download (for --families)
# ---------------------------------------------------------------------------

def gbif_taxon_key(name: str, rank: str = "FAMILY") -> str:
    """Resolve a taxon name to its GBIF usageKey via the species/match API.

    Constrained to kingdom Plantae. Without it, a name that is a homonym
    across kingdoms matches nothing at all rather than picking one: 'Salacia'
    is both a plant genus (Celastraceae) and an animal genus, and GBIF
    answered matchType=NONE for it. Every taxon this pipeline handles is a
    plant, and the constraint leaves unambiguous names untouched (verified:
    Rubiaceae, Olacaceae, Opiliaceae, Ebenaceae, Connaraceae, Icacinales,
    Uvaria, Psychotria all resolve to the same usageKey with and without it).
    """
    url = (GBIF_SPECIES_MATCH
           + "?" + urllib.parse.urlencode({"name": name, "rank": rank,
                                           "kingdom": "Plantae",
                                           "verbose": "false"}))
    data = gbif_get(url)
    got_rank = (data.get("rank") or "").upper()
    # Reject anything that isn't a match AT THE REQUESTED RANK. Supplying
    # kingdom=Plantae makes GBIF fall back to the kingdom itself when the name
    # matches nothing — 'Notarealgenusxyz' returns matchType=HIGHERRANK,
    # rank=KINGDOM, usageKey=6 (Plantae) with confidence 99. Accepting that
    # would turn one typo into a download of every plant on GBIF, so the rank
    # check is what makes the kingdom constraint safe.
    if (data.get("matchType") in (None, "NONE", "HIGHERRANK")
            or not data.get("usageKey")
            or got_rank != rank.upper()):
        # Note: GBIF reports a high confidence alongside matchType=NONE and
        # for HIGHERRANK backoffs, which reads as a confident success. Don't
        # repeat it — it says nothing about whether we got what we asked for.
        detail = ""
        if got_rank and got_rank != rank.upper():
            detail = (f" — GBIF matched '{data.get('canonicalName')}' at rank "
                      f"{got_rank}, not {rank.upper()}")
        raise ValueError(
            f"GBIF could not match {rank} '{name}' in kingdom Plantae "
            f"(matchType={data.get('matchType')}){detail}. Check the spelling, "
            f"or whether the name is a synonym or sits at a different rank — "
            f"try https://www.gbif.org/species/search?q={urllib.parse.quote(name)}"
        )
    key = str(data["usageKey"])
    confidence = data.get("confidence", "?")
    matched = data.get("canonicalName") or data.get("scientificName") or name
    print(f"  {name} → taxon key {key} ({matched}, confidence {confidence})")
    return key


def request_gbif_download(
    families: list[str],
    continent: str | None,
    countries: list[str] | None,
    exclude_countries: list[str] | None,
    basis_of_record: str | None,
    username: str,
    password: str,
    dest: Path,
    rank: str = "FAMILY",
) -> Path:
    """Submit a GBIF bulk download for one or more taxa of the given ``rank``
    (FAMILY by default; also ORDER or GENUS), poll until ready, save zip to dest.

    A GBIF ``TAXON_KEY`` predicate matches the taxon *and all its descendants*,
    so a single ORDER key pulls every record in that order.
    """
    predicates: list[dict] = []

    # Resolve each taxon name to a GBIF key; the download API requires numeric keys.
    print(f"Resolving GBIF taxon keys for {len(families)} {rank.lower()}(s)...")
    fam_preds = [{"type": "equals", "key": "TAXON_KEY", "value": gbif_taxon_key(f, rank)} for f in families]
    predicates.append(fam_preds[0] if len(fam_preds) == 1 else {"type": "or", "predicates": fam_preds})

    predicates.append({"type": "equals", "key": "MEDIA_TYPE", "value": "StillImage"})

    if basis_of_record:
        predicates.append({"type": "equals", "key": "BASIS_OF_RECORD", "value": basis_of_record})

    if continent:
        predicates.append({"type": "equals", "key": "CONTINENT", "value": continent})

    if countries:
        cp = [{"type": "equals", "key": "COUNTRY", "value": c} for c in countries]
        predicates.append(cp[0] if len(cp) == 1 else {"type": "or", "predicates": cp})

    if exclude_countries:
        for c in exclude_countries:
            predicates.append({"type": "not", "predicate": {"type": "equals", "key": "COUNTRY", "value": c}})

    predicate = predicates[0] if len(predicates) == 1 else {"type": "and", "predicates": predicates}
    payload = json.dumps({"predicate": predicate}).encode()

    cred = base64.b64encode(f"{username}:{password}".encode()).decode()
    auth_headers = {**HEADERS, "Authorization": f"Basic {cred}", "Content-Type": "application/json"}

    print(f"Submitting GBIF download request for: {', '.join(families)}")
    req = urllib.request.Request(GBIF_DOWNLOAD_API, data=payload, headers=auth_headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            download_key = resp.read().decode().strip().strip('"')
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"GBIF download request failed ({e.code}): {e.read().decode()}") from e

    print(f"  Download key: {download_key}")
    print("  Polling for completion (GBIF typically takes 1–10 minutes)...")

    status_url = GBIF_DOWNLOAD_INFO.format(key=download_key)
    poll_interval = 20
    while True:
        time.sleep(poll_interval)
        info = gbif_get(status_url)
        status = info.get("status", "UNKNOWN")
        size = info.get("size", 0)
        size_str = f"  {size/1e6:.0f} MB" if size else ""
        print(f"  Status: {status}{size_str}      ", end="\r", flush=True)
        if status == "SUCCEEDED":
            download_link = info["downloadLink"]
            break
        if status in ("FAILED", "KILLED", "CANCELLED"):
            raise RuntimeError(f"GBIF download {download_key} ended with status {status}")
        poll_interval = min(poll_interval * 1.5, 60)

    print(f"\n  Downloading zip from {download_link}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(download_link, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=300) as resp:
        total = int(resp.headers.get("Content-Length", 0) or 0)
        downloaded = 0
        with open(dest, "wb") as f:
            while chunk := resp.read(1024 * 1024):
                f.write(chunk)
                downloaded += len(chunk)
                if total:
                    print(f"  {downloaded/1e6:.1f} / {total/1e6:.1f} MB", end="\r", flush=True)
    print(f"\n  Saved: {dest}")
    return dest


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    global PER_HOST_CONCURRENCY, PER_HOST_DELAY
    parser = argparse.ArgumentParser(
        description="Download GBIF herbarium images and build a specsin CSV.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--dwca", type=Path, default=None, metavar="ZIP",
                        help="Path to a locally saved GBIF DwC-A ZIP file. "
                             "When provided, skips the API search entirely.")

    group = parser.add_mutually_exclusive_group()
    group.add_argument("--family", metavar="FAMILY",
                       help="Plant family to query or filter (e.g. Ebenaceae)")
    group.add_argument("--genus",  metavar="GENUS",
                       help="Plant genus to query or filter (e.g. Diospyros)")
    group.add_argument("--order",  metavar="ORDER",
                       help="Plant order for a GBIF bulk download (e.g. Icacinales). "
                            "Resolves the order's taxon key and downloads all "
                            "descendant records as one DwC-A. Requires GBIF_USER "
                            "and GBIF_PASSWORD env vars.")
    group.add_argument("--families", nargs="+", metavar="FAMILY",
                       help="Two or more families for a combined GBIF bulk download. "
                            "Requires GBIF_USER and GBIF_PASSWORD env vars. "
                            "Downloads a single DwC-A zip covering all families at once. "
                            "Use --dwca-out to control where the zip is saved.")

    parser.add_argument("--continent", metavar="CONTINENT", default=None,
                        help=f"GBIF continent code: {', '.join(sorted(VALID_CONTINENTS))}")
    parser.add_argument("--basis-of-record", metavar="BASIS", default="PRESERVED_SPECIMEN",
                        help="Basis of record filter for DwC-A (default: PRESERVED_SPECIMEN). "
                             "Use 'any' to skip this filter.")

    country_group = parser.add_mutually_exclusive_group()
    country_group.add_argument("--countries", nargs="+", metavar="CC",
                               help="Only include these ISO country codes (e.g. ZA NG TZ)")
    country_group.add_argument("--exclude-countries", nargs="+", metavar="CC",
                               help="Exclude these ISO country codes (e.g. MG to skip Madagascar)")

    parser.add_argument("--output-dir", type=Path, default=None, metavar="DIR",
                        help="Directory for downloaded images (default: ./<taxon>_images/)")
    parser.add_argument("--specsin", type=Path, default=None, metavar="CSV",
                        help="specsin CSV to create/update (default: ./<taxon>_specsin.csv)")
    parser.add_argument("--workers", type=int, default=8,
                        help="Parallel download threads when --per-host-workers "
                             "is 0 (default: 8). With the per-host cap on, each "
                             "host gets its own pool of that many threads.")
    parser.add_argument("--sample-seed", type=int, default=0, metavar="N",
                        help="Seed for the --max-per-species/genus/family "
                             "subsampling (default: 0). Fixed by default so a "
                             "resumed download picks the SAME specimens and "
                             "skips what's already on disk. Change it only to "
                             "deliberately draw a different sample.")
    parser.add_argument("--no-balance-herbaria", action="store_true",
                        help="With --max-per-species/genus/family, draw each "
                             "capped taxon's sample purely at random. By default "
                             "the sample is spread evenly across herbaria "
                             "(institutionCode): one sheet from each in turn "
                             "until the cap is met, so no single herbarium "
                             "dominates a species.")
    parser.add_argument("--per-host-workers", type=int,
                        default=PER_HOST_CONCURRENCY, metavar="N",
                        help=f"Max concurrent requests to any single image host "
                             f"(default: {PER_HOST_CONCURRENCY}). --workers is a "
                             f"global pool; without this cap every worker can "
                             f"pile onto one provider and get the machine "
                             f"firewalled. 0 disables the cap.")
    parser.add_argument("--per-host-delay", type=float, nargs="+",
                        default=list(PER_HOST_DELAY), metavar="SEC",
                        help="Gap between the starts of successive requests to "
                             "any single image host, in seconds: one value, or "
                             "MIN MAX for a random gap (default: 1 2). Different "
                             "hosts are still fetched in parallel. 0 disables "
                             "pacing.")
    parser.add_argument("--host-workers", action="append", default=[], metavar="HOST=N",
                        help="Allow N concurrent requests to one host instead of "
                             "--per-host-workers, e.g. a CDN serving very large "
                             "files. Repeat for more hosts.")
    parser.add_argument("--host-delay", action="append", default=[], metavar="HOST=SEC",
                        help="Pace one host differently from --per-host-delay: "
                             "HOST=SEC or HOST=MIN-MAX, e.g. "
                             "--host-delay images.mobot.org=0.5-1. Repeat for more "
                             "hosts. Use only for big providers that are known to "
                             "take it; refusals still trigger the usual back-off.")
    parser.add_argument("--max-size", type=int, default=0, metavar="PX",
                        help="Resize so the longer side <= PX using PIL (default: disabled). "
                             "Prefer a separate DALI post-processing pass for bulk resizing.")
    parser.add_argument("--iiif-size", default=None, metavar="PX_OR_MAX",
                        help="For IIIF image URLs, request this size instead of the default "
                             "thumbnail. Use a pixel count (e.g. 2048 → !2048,2048 fit-box) "
                             "or 'max' for full resolution. Falls back to the original URL "
                             "if the server rejects the request. Omit to use GBIF defaults.")
    parser.add_argument("--limit", type=int, default=None,
                        help="Max records to process — useful for testing")
    parser.add_argument("--max-per-species", type=int, default=0, metavar="N",
                        help="Randomly subsample to at most N records per species before "
                             "downloading (0 = no cap).  Applied after --limit.")
    parser.add_argument("--max-per-genus", type=int, default=0, metavar="N",
                        help="Randomly subsample to at most N records per genus "
                             "(0 = no cap).  Applied after --max-per-species.")
    parser.add_argument("--max-per-family", type=int, default=0, metavar="N",
                        help="Randomly subsample to at most N records per family, "
                             "ensuring at least 1 record per genus when possible "
                             "(0 = no cap).  Applied after --max-per-genus.")
    parser.add_argument("--from-specsin", type=Path, default=None, metavar="CSV",
                        help="Download images for records listed in an existing specsin CSV "
                             "instead of querying GBIF or parsing a DwC-A.  The specsin "
                             "provides image URLs and metadata; --limit and per-taxon caps "
                             "may still be applied.")
    parser.add_argument("--specsin-only", action="store_true",
                        help="Parse, filter, and sample records, then write the specsin CSV "
                             "and exit WITHOUT downloading any images.")
    parser.add_argument("--skip-failed", action="store_true",
                        help="When loading from --from-specsin, skip records whose "
                             "input row already has hasfile=False (i.e. failed in a "
                             "previous run). Big speed-up for re-runs since failed "
                             "URLs cost up to ~90s each to retry. Omit (default) "
                             "to retry every failed row.")
    parser.add_argument("--dwca-out", type=Path, default=None, metavar="ZIP",
                        help="Where to save the downloaded DwC-A zip when using --families "
                             "(default: ./<joined_names>.zip next to --specsin).")

    args = parser.parse_args()

    if (not args.dwca and not args.family and not args.genus and not args.order
            and not args.families and not args.from_specsin):
        parser.error("Provide --from-specsin, --family, --genus, --order, --families, or --dwca.")

    if args.continent and args.continent.upper() not in VALID_CONTINENTS:
        parser.error(f"Unknown continent '{args.continent}'. Valid: {', '.join(sorted(VALID_CONTINENTS))}")

    if args.from_specsin:
        taxon = args.from_specsin.stem
    elif args.families:
        taxon = "_".join(safe_name(f) for f in args.families)
    else:
        taxon = (args.family or args.genus or args.order
                 or (args.dwca.stem if args.dwca else "download"))
    taxon_key = safe_name(taxon)
    out_dir   = args.output_dir or Path(f"{taxon_key}_images")
    specsin_path = args.specsin or Path(f"{taxon_key}_specsin.csv")

    max_size  = args.max_size if args.max_size and args.max_size > 0 else None
    iiif_size = args.iiif_size.strip() if args.iiif_size else None

    out_dir.mkdir(parents=True, exist_ok=True)

    # Load existing specsin (for species verification / merging)
    existing = load_specsin(specsin_path)
    print(f"Loaded {len(existing)} existing records from {specsin_path}")

    # Get records — from specsin CSV, local DwC-A ZIP, or live GBIF API
    basis_of_record = args.basis_of_record.strip()
    if basis_of_record.lower() == "any":
        basis_of_record = None
    kw = dict(
        family=args.family,
        genus=args.genus,
        continent=args.continent.upper() if args.continent else None,
        countries=[c.upper() for c in args.countries] if args.countries else None,
        exclude_countries=[c.upper() for c in args.exclude_countries] if args.exclude_countries else None,
        basis_of_record=basis_of_record,
    )
    if args.from_specsin:
        if not args.from_specsin.exists():
            raise FileNotFoundError(f"Specsin not found: {args.from_specsin}")
        records = specsin_to_records(args.from_specsin)
        print(f"Loaded {len(records)} records from specsin: {args.from_specsin}")
        if args.skip_failed:
            before = len(records)
            records = [r for r in records if r.pop("_hasfile_prev", "") != "false"]
            skipped = before - len(records)
            print(f"--skip-failed: dropped {skipped:,} records previously marked "
                  f"hasfile=False ({len(records):,} remain). Use --retry-failed "
                  f"or omit --skip-failed to retry them.")
        else:
            for r in records:
                r.pop("_hasfile_prev", None)
    elif args.families:
        gbif_user = os.environ.get("GBIF_USER", "").strip()
        gbif_pass = os.environ.get("GBIF_PASSWORD", "").strip()
        if not gbif_user or not gbif_pass:
            parser.error("--families requires GBIF credentials. "
                         "Set GBIF_USER and GBIF_PASSWORD environment variables.")
        dwca_out = args.dwca_out or specsin_path.parent / f"{taxon_key}.zip"
        if dwca_out.exists():
            print(f"  Reusing existing DwC-A zip: {dwca_out}")
        else:
            dwca_out = request_gbif_download(
                families=args.families,
                continent=kw["continent"],
                countries=kw["countries"],
                exclude_countries=kw["exclude_countries"],
                basis_of_record=kw["basis_of_record"],
                username=gbif_user,
                password=gbif_pass,
                dest=dwca_out,
            )
        records = load_dwca(dwca_out, **kw)
    elif args.order:
        gbif_user = os.environ.get("GBIF_USER", "").strip()
        gbif_pass = os.environ.get("GBIF_PASSWORD", "").strip()
        if not gbif_user or not gbif_pass:
            parser.error("--order requires GBIF credentials. "
                         "Set GBIF_USER and GBIF_PASSWORD environment variables.")
        dwca_out = args.dwca_out or specsin_path.parent / f"{taxon_key}.zip"
        if dwca_out.exists():
            print(f"  Reusing existing DwC-A zip: {dwca_out}")
        else:
            dwca_out = request_gbif_download(
                families=[args.order],
                continent=kw["continent"],
                countries=kw["countries"],
                exclude_countries=kw["exclude_countries"],
                basis_of_record=kw["basis_of_record"],
                username=gbif_user,
                password=gbif_pass,
                dest=dwca_out,
                rank="ORDER",
            )
        records = load_dwca(dwca_out, **kw)
    elif args.dwca:
        records = load_dwca(args.dwca, **kw)
    elif args.family or args.genus:
        records = search_occurrences(**kw)
    else:
        parser.error("Provide --from-specsin, --dwca, --family, --genus, --order, or --families to specify "
                      "which records to download.")

    if args.limit:
        records = records[: args.limit]

    # --- per-taxon caps (applied in order: species → genus → family) ---
    # Bias every cap toward specimens already downloaded, so a resumed run
    # skips them instead of drawing a fresh sample it has to fetch.
    have_local = local_image_predicate(out_dir)
    # Spread each capped taxon across herbaria rather than copying GBIF's mix.
    by_herb = None if args.no_balance_herbaria else herbarium_of

    if args.max_per_species and args.max_per_species > 0:
        by_species: dict[str, list] = {}
        for r in records:
            sp = (r.get("species") or r.get("genus") or "unknown").strip()
            by_species.setdefault(sp, []).append(r)
        records = []
        for sp, recs in by_species.items():
            records.extend(stable_sample(recs, args.max_per_species, sp,
                                         args.sample_seed, prefer=have_local, group=by_herb))
        print(f"After per-species cap ({args.max_per_species}): {len(records)} records "
              f"across {len(by_species)} species/taxa")

    if args.max_per_genus and args.max_per_genus > 0:
        by_genus: dict[str, list] = {}
        for r in records:
            g = (r.get("genus") or "unknown").strip()
            by_genus.setdefault(g, []).append(r)
        records = []
        for g, recs in by_genus.items():
            records.extend(stable_sample(recs, args.max_per_genus, g,
                                         args.sample_seed, prefer=have_local, group=by_herb))
        print(f"After per-genus cap ({args.max_per_genus}): {len(records)} records "
              f"across {len(by_genus)} genera")

    if args.max_per_family and args.max_per_family > 0:
        by_family: dict[str, list] = {}
        for r in records:
            f = (r.get("family") or "unknown").strip()
            by_family.setdefault(f, []).append(r)
        records = []
        for fam, frecs in by_family.items():
            if len(frecs) <= args.max_per_family:
                records.extend(frecs)
            else:
                # Stratified: at least 1 per genus, remainder filled randomly
                by_gen: dict[str, list] = {}
                for r in frecs:
                    g = (r.get("genus") or "unknown").strip()
                    by_gen.setdefault(g, []).append(r)

                cap = args.max_per_family
                selected: list[dict] = []
                selected_keys: set[str] = set()

                # Floor: 1 per genus (deterministic pick within each). Iterate
                # genera in a fixed order too — dict order follows the input.
                for g in sorted(by_gen):
                    if len(selected) < cap:
                        pick = stable_sample(by_gen[g], 1, f"{fam}/{g}",
                                             args.sample_seed, prefer=have_local, group=by_herb)[0]
                        selected.append(pick)
                        selected_keys.add(pick.get("key", ""))

                # Fill remainder from the pool, deterministically
                if len(selected) < cap:
                    pool = [r for r in frecs if r.get("key", "") not in selected_keys]
                    needed = cap - len(selected)
                    if pool:
                        selected.extend(stable_sample(
                            pool, min(needed, len(pool)), f"{fam}/fill",
                            args.sample_seed, prefer=have_local, group=by_herb))

                records.extend(selected)
        print(f"After per-family cap ({args.max_per_family}): {len(records)} records "
              f"across {len(by_family)} families")

    total = len(records)
    print(f"\n{total} records after all filters/caps.")

    if args.specsin_only:
        # Convert records to specsin rows and write CSV — no downloads.
        rows: dict[str, dict] = {}
        for r in records:
            url = get_image_urls(r)
            row = record_to_row(r, "", False, image_url=url[0] if url else "")
            rows[row["catalogNumber"]] = row
        save_specsin(specsin_path, rows)
        print(f"Specsin-only mode: {len(rows)} rows written, no images downloaded.")
        return

    if args.per_host_workers and args.per_host_workers > 0:
        PER_HOST_CONCURRENCY = args.per_host_workers
    else:
        PER_HOST_CONCURRENCY = args.workers  # cap disabled — no limit below the pool

    d = [max(0.0, x) for x in args.per_host_delay[:2]]
    PER_HOST_DELAY = (min(d), max(d))
    for spec in args.host_workers:
        h, sep, v = spec.partition("=")
        if not sep or not h.strip() or not v.strip().isdigit() or int(v) < 1:
            parser.error(f"--host-workers {spec!r}: expected HOST=N")
        HOST_CONCURRENCY[h.strip().lower()] = int(v)
    for spec in args.host_delay:
        h, sep, v = spec.partition("=")
        try:
            lo_hi = [max(0.0, float(x)) for x in v.split("-")]
        except ValueError:
            lo_hi = []
        if not sep or not h.strip() or not 1 <= len(lo_hi) <= 2:
            parser.error(f"--host-delay {spec!r}: expected HOST=SEC or HOST=MIN-MAX")
        HOST_DELAYS[h.strip().lower()] = (min(lo_hi), max(lo_hi))
    pace = (f"{PER_HOST_DELAY[0]:g}–{PER_HOST_DELAY[1]:g} s between requests per host"
            if PER_HOST_DELAY[1] > 0 else "no per-host delay")
    print(f"\nProcessing {total} records with {args.workers} workers "
          f"(max {PER_HOST_CONCURRENCY} concurrent per host, {pace})...")
    for h, (lo, hi) in sorted(HOST_DELAYS.items()):
        print(f"  {h}: {lo:g}–{hi:g} s between requests")
    for h, n in sorted(HOST_CONCURRENCY.items()):
        print(f"  {h}: up to {n} concurrent requests")
    print(f"Output directory: {out_dir}\n")

    newly_downloaded = failed = species_updated = 0

    # Start with a copy of existing rows; new/updated rows will overwrite
    updated: dict[str, dict] = dict(existing)

    # Checkpoint specsin.csv periodically so an interrupted run (lost pod
    # connection, cancelled step) keeps the metadata for everything downloaded
    # so far — otherwise it was only written once, at the very end, and a
    # crash left the images on disk with no updated specsin.
    _SPECSIN_SAVE_INTERVAL = 30.0   # seconds
    last_save = time.time()

    # Interleave hosts. A DwC-A lists records dataset by dataset, so in file
    # order every worker queues on the same host's pacing gap and the whole
    # download runs at one host's rate. Spread each host's records evenly over
    # the run instead, ordering by how far through its own host's list a record
    # is. (A strict round-robin, one record per host per turn, gave a host
    # holding 19% of the records 1/67 of the turns, so every host crawled at
    # the pace of the whole rotation, which dead hosts' timeouts set.)
    if PER_HOST_DELAY[1] > 0:
        hosts = []
        for r in records:
            u = get_image_urls(r)
            hosts.append(_host_of(u[0]) if u else "")
        per_host = Counter(hosts)
        seen: Counter = Counter()
        keyed = []
        for i, (r, h) in enumerate(zip(records, hosts)):
            keyed.append(((seen[h] + 0.5) / per_host[h], i, r))
            seen[h] += 1
        records = [r for _, _, r in sorted(keyed, key=lambda t: t[:2])]

    # One small pool per image host, sized to that host's connection cap. With
    # a single shared pool, a worker that picks up a record for a busy host
    # waits for that host's slot, so slow and dead hosts gradually park most
    # of the workers and fast hosts sit idle with free slots. Separate pools
    # keep each host at its own pace; per-host limits and pacing are unchanged.
    # --workers sizes the shared pool used only when the per-host cap is off.
    pools: list[ThreadPoolExecutor] = []
    futures = {}
    if args.per_host_workers and args.per_host_workers > 0:
        by_host: dict[str, list[dict]] = {}
        for r in records:
            u = get_image_urls(r)
            by_host.setdefault(_host_of(u[0]) if u else "", []).append(r)
        n_threads = 0
        for h, recs in by_host.items():
            n = min(len(recs), HOST_CONCURRENCY.get(h.lower(), PER_HOST_CONCURRENCY))
            pool = ThreadPoolExecutor(max_workers=n, thread_name_prefix=h or "nohost")
            pools.append(pool)
            n_threads += n
            for r in recs:
                futures[pool.submit(process_record, r, out_dir, max_size, iiif_size)] = r
        print(f"{len(by_host)} hosts, {n_threads} download threads "
              f"(one pool per host)\n")
    else:
        pool = ThreadPoolExecutor(max_workers=args.workers)
        pools.append(pool)
        futures = {pool.submit(process_record, r, out_dir, max_size, iiif_size): r for r in records}

    try:
        if tqdm is not None:
            # mininterval/miniters throttle the refresh rate. Without these,
            # tqdm emits a refresh for every postfix update / write, which
            # the webui's SSH-stream reader splits on \r and renders as N
            # separate lines all showing the same count before the next jump.
            completed = tqdm(
                as_completed(futures), total=total,
                desc="Downloading", unit="img",
                dynamic_ncols=True,
                postfix={"new": 0, "fail": 0, "sp_upd": 0},
                mininterval=5.0,
                miniters=50,
            )
        else:
            completed = as_completed(futures)

        for future in completed:
            row, catalog, n_ok, n_fail = future.result()
            newly_downloaded += n_ok
            failed           += n_fail

            # Verify / update species against what GBIF currently says
            if catalog in existing:
                old_species = existing[catalog].get("species", "")
                new_species = row["species"]
                if old_species != new_species:
                    msg = f"  Species update [{catalog}]: '{old_species}' → '{new_species}'"
                    if tqdm is not None:
                        tqdm.write(msg)
                    else:
                        print(msg)
                    species_updated += 1
                merged = dict(existing[catalog])
                for field in ("species", "verbatimName", "indet",
                              "decimalLatitude", "decimalLongitude",
                              "coordinateUncertaintyInMeters", "gbifID"):
                    merged[field] = row[field]
                if row["hasfile"]:
                    merged["fname"]   = row["fname"]
                    merged["hasfile"] = row["hasfile"]
                updated[catalog] = merged
            else:
                updated[catalog] = row

            if tqdm is not None:
                completed.set_postfix({"new": newly_downloaded, "fail": failed,
                                       "sp_upd": species_updated})

            # Periodic checkpoint so an interruption doesn't lose this run's
            # metadata. save_specsin writes atomically; time-throttled to bound
            # rewrite churn on large specsins.
            if time.time() - last_save >= _SPECSIN_SAVE_INTERVAL:
                save_specsin(specsin_path, updated)
                last_save = time.time()
    finally:
        for pool in pools:
            pool.shutdown(wait=True, cancel_futures=True)

    print(
        f"\nDone — {newly_downloaded} new images downloaded, "
        f"{failed} failures, {species_updated} species name(s) updated."
    )

    limited = rate_limited_hosts()
    if limited:
        print("\nHosts that kept refusing after back-offs (rate limit — skipped):")
        for host, n in sorted(limited.items()):
            print(f"  {host:44s} gave up after {n} back-offs")
        print("  Their remaining specimens are marked hasfile=False. Re-run later "
              "with a larger --per-host-delay; do not route around the block.")

    dead = {h: n for h, n in blocked_hosts().items() if h not in limited}
    if dead:
        print("\nHosts abandoned this run (refused everything, served nothing):")
        for host, n in sorted(dead.items(), key=lambda kv: -kv[1]):
            print(f"  {host:44s} {n:>6,} refusals before skip")
        print("  Their specimens are marked hasfile=False. Some providers "
              "(e.g. mediaphoto.mnhn.fr) sit behind a bot challenge and cannot "
              "be fetched by any script.")

    cooling = cooling_hosts()
    if cooling:
        print("\nHosts still in back-off when the run ended (stopped answering):")
        for host, back in sorted(cooling.items(), key=lambda kv: -kv[1]):
            print(f"  {host:44s} backing off {back / 60:.0f} min")
        print("  A host that stops accepting connections mid-run has usually "
              "rate-limited or firewalled this machine. Lower --workers before "
              "retrying; do not route around the block.")

    save_specsin(specsin_path, updated)


if __name__ == "__main__":
    main()
