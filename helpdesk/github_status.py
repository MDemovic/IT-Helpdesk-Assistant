import json
from datetime import datetime, timezone

import httpx

ENDPOINT = "https://www.githubstatus.com/api/v2/summary.json"
MAX_BYTES = 1_000_000
MAX_RECORDS = 100
TIMEOUT = 5.0
STATUS_INDICATORS = {"none", "minor", "major", "critical", "maintenance"}
COMPONENT_STATUSES = {
    "operational", "degraded_performance", "partial_outage", "major_outage", "under_maintenance",
}


class GitHubStatusError(Exception):
    pass


def text_field(record, key):
    value = record[key]
    if not isinstance(value, str):
        raise ValueError(f"Invalid {key}")
    text = value.strip()
    if not text or len(value) > 256 or not value.isprintable():
        raise ValueError(f"Invalid {key}")
    return text


def timestamp_field(record, key):
    value = datetime.fromisoformat(text_field(record, key))
    if value.utcoffset() is None:
        raise ValueError(f"Missing timezone for {key}")
    return value.astimezone(timezone.utc).isoformat(timespec="seconds")


def record_list(data, key):
    records = data[key]
    if not isinstance(records, list) or len(records) > MAX_RECORDS:
        raise ValueError(f"Invalid {key} list")
    return records


def summary_evidence(data, retrieved_at):
    context, sources = [], {}

    def add_record(key, title, content):
        source_id = f"github:{key}"
        context.append({
            "id": source_id, "title": title, "content": content, "source_type": "external",
        })
        sources[source_id] = f"GitHub Status | {ENDPOINT} | {title} | retrieved {retrieved_at}"

    status = data["status"]
    indicator = text_field(status, "indicator")
    if indicator not in STATUS_INDICATORS:
        raise ValueError("Unknown status indicator")
    description = text_field(status, "description")
    components = record_list(data, "components")
    incidents = record_list(data, "incidents")
    maintenance_events = record_list(data, "scheduled_maintenances")
    if not components:
        raise ValueError("Missing component statuses")

    add_record(
        "overall", "Overall GitHub availability",
        f"GitHub Status reports {description}. Overall indicator: {indicator}.",
    )
    for number, component in enumerate(components, 1):
        name = text_field(component, "name")
        state = text_field(component, "status")
        if state not in COMPONENT_STATUSES:
            raise ValueError("Unknown component status")
        display_status = state.replace("_", " ")
        add_record(f"component:{number}", f"Component: {name}", f"GitHub {name} has status: {display_status}.")

    add_record("incidents", "Unresolved incidents", f"GitHub Status lists {len(incidents)} unresolved incidents.")
    for number, incident in enumerate(incidents, 1):
        name = text_field(incident, "name")
        state = text_field(incident, "status")
        impact = text_field(incident, "impact")
        add_record(f"incident:{number}", f"Incident: {name}", f"GitHub incident {name}: status {state}; impact {impact}.")

    add_record(
        "maintenance", "Scheduled maintenance",
        f"GitHub Status lists {len(maintenance_events)} upcoming or in-progress maintenance events.",
    )
    for number, event in enumerate(maintenance_events, 1):
        name = text_field(event, "name")
        state = text_field(event, "status")
        start = timestamp_field(event, "scheduled_for")
        end = timestamp_field(event, "scheduled_until")
        add_record(
            f"maintenance:{number}", f"Maintenance: {name}",
            f"GitHub maintenance {name}: status {state}; scheduled from {start} through {end} (UTC).",
        )
    return context, sources


def fetch_github_status():
    body = bytearray()
    try:
        with httpx.stream(
            "GET", ENDPOINT, headers={"Accept": "application/json", "Cache-Control": "no-cache"},
            timeout=TIMEOUT, follow_redirects=False, trust_env=False,
        ) as response:
            response.raise_for_status()
            for block in response.iter_bytes():
                # Check the limit before retaining the block.
                if len(body) + len(block) > MAX_BYTES:
                    raise ValueError("Response exceeds size limit")
                body.extend(block)
        retrieved_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        return summary_evidence(json.loads(body), retrieved_at)
    except (httpx.HTTPError, ValueError, TypeError, KeyError, OverflowError, RecursionError) as error:
        raise GitHubStatusError("Could not verify the live GitHub Status response") from error
