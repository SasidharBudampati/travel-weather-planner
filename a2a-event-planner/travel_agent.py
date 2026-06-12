"""
Venue Agent — A2A HTTP server for venue discovery and filtering.

Serves venue data from venue_data.json and filters based on constraints
such as city, event type, time preference, and weather mitigations.

Usage:
    uv run venue_agent.py
"""

import json
from contextlib import asynccontextmanager
from pathlib import Path

from distro import info
import uvicorn
from fastapi import FastAPI

from a2a_protocol import (
    AgentCard,
    AgentCapabilities,
    AgentSkill,
    TaskSendRequest,
    TaskSendResponse,
    TaskState,
    TaskStatus,
    extract_data,
    make_agent_message,
)

# ---------------------------------------------------------------------------
# Travel data
# ---------------------------------------------------------------------------

TRAVEL_LOCATIONS: list[dict] = []

def load_travel_locations():
    global TRAVEL_LOCATIONS
    travel_path = Path(__file__).parent / "travel_data.json"
    TRAVEL_LOCATIONS = json.loads(travel_path.read_text())
    print(f"  Loaded {len(TRAVEL_LOCATIONS)} travel locations from {travel_path.name}")
    print(f"  Sample travel location: {TRAVEL_LOCATIONS[0] if TRAVEL_LOCATIONS else 'None'}")

# ---------------------------------------------------------------------------
# Venue filtering logic
# ---------------------------------------------------------------------------

def find_travel_paths(
    to_city: str = "",
    to_state: str = "",
    from_city: str = "",
    from_state: str = "",
    guest_count: int = 0,
    time_preference: str = "",
    other_details: str = "",
) -> list[dict]:
    """Filter venues based on constraints. Returns matching venues with scores."""
    results = []
    print(f"Evaluating travel locationssss: {TRAVEL_LOCATIONS[0] if TRAVEL_LOCATIONS else 'None'}")
    flat_routes = []
    for to_city_from_file, info in TRAVEL_LOCATIONS[0].items():
        # City filter
        for origin, price in info["flights"].items():
            travel_hours = info["travel_time_hours"][origin]
            if(from_state and origin.replace("from_", "").lower() != from_state.lower()):
                continue
            flat_routes.append({
                "from_city": origin.replace("from_", ""),
                "to_city": to_city_from_file,
                "flight_price": price,
                "travel_hours": travel_hours,
                "avg_hotel_per_night": info["avg_hotel_per_night"],
                "upcoming_events": info["upcoming_events"],
                "peak_season": info["peak_season"]
            })

        # # Score the venue (higher = better match for constraints)
        # score = 0
        # if travel_location["covered"]:
        #     score += 2
        # if "AC_indoor_backup" in travel_location["amenities"]:
        #     score += 3
        # if "shade_structures" in venue["amenities"]:
        #     score += 1
        # if "fans" in venue["amenities"] or "misting_stations" in venue["amenities"]:
        #     score += 1
        # if "heaters" in venue["amenities"]:
        #     score += 1
    print(f"Routes : {flat_routes}")

    # results.append({**flat_routes, "match_score": {}})
    # results.sort(key=lambda v: v["match_score"], reverse=True)
    return flat_routes


# ---------------------------------------------------------------------------
# FastAPI app with A2A endpoints
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    print("Travel plan Agent starting...")
    load_travel_locations()
    print("  Travel plan Agent ready on http://localhost:5003")
    yield


app = FastAPI(lifespan=lifespan)


AGENT_CARD = AgentCard(
    name="Travel Plan Agent",
    description="Discovers and recommends travel destinations based on location, budget, "
                "weather constraints, and travel preferences. Can adjust recommendations when "
                "given weather-related constraints like heat, rain, or wind.",
    url="http://localhost:5003",
    version="1.0",
    capabilities=AgentCapabilities(streaming=False),
    skills=[
        AgentSkill(
            id="find_travel_paths",
            name="Travel plan Discovery",
            description="Find and filter travel destinations by city, capacity, time slot, "
                        "and weather mitigation features.",
            tags=["travel", "destination", "planning"],
            examples=[
                "Find outdoor venues in Austin TX",
                "Find covered evening venues in Miami for 100 guests",
            ],
        ),
        AgentSkill(
            id="adjust_travel_paths",
            name="Travel plan Adjustment",
            description="Re-filter travel destinations with additional weather constraints "
                        "(e.g. require cover, shift to evening, need indoor backup).",
            tags=["travel", "weather", "adjustment"],
            examples=[
                "Re-evaluate Austin venues: avoid afternoon heat, prefer covered",
            ],
        ),
    ],
)


@app.get("/.well-known/agent.json")
async def get_agent_card():
    return AGENT_CARD.model_dump()


@app.post("/a2a/tasks/send")
async def handle_task(request: TaskSendRequest):
    """Handle an incoming A2A task — find or adjust venue recommendations."""
    data = extract_data(request.message)

    from_city = data.get("from_city", "")
    from_state = data.get("from_state", "")
    to_city = data.get("to_city", "")
    to_state = data.get("to_state", "")
    avg_hotel_per_night = data.get("avg_hotel_per_night", "")
    travel_time_hours = data.get("travel_time_hours", "")
    upcoming_events = data.get("upcoming_events", "")    
    peak_season = data.get("peak_season", "")
    guest_count = data.get("guest_count") or 0
    time_preference = data.get("time_preference", "")
    other_details = data.get("other_details", "")

    action = data.get("action", "find_travel_paths")

    print(f"  Task {request.id[:8]}... | action={action} from city={from_city} to city={to_city} "
          f"time={time_preference or 'any'} for {guest_count} guests. Other details: {other_details}")

    travel_paths = find_travel_paths(
        to_city=to_city,
        to_state=to_state,
        from_city=from_city,
        from_state=from_state,
        guest_count=guest_count,
        time_preference=time_preference,
        other_details=other_details
   )

    # Build response
    travel_summaries = []
    for v in travel_paths:
        travel_summaries.append({
            "to_city": v["to_city"],
            "from_city": v["from_city"],
            "avg_hotel_per_night": v["avg_hotel_per_night"],
            "travel_hours": v["travel_hours"],
            "upcoming_events": v["upcoming_events"],
            "peak_season": v["peak_season"]
        })

    # adjustments = ""
    # if action == "adjust_venues":
    #     filters_applied = []
    #     if time_preference:
    #         filters_applied.append(f"time={time_preference}")
    #     if require_covered:
    #         filters_applied.append("covered/shaded required")
    #     if require_indoor_backup:
    #         filters_applied.append("indoor backup required")
    #     adjustments = f"Adjusted with constraints: {', '.join(filters_applied)}"

    text = f"Found {len(travel_summaries)} travel path(s) for {to_city}"
    # if adjustments:
    #     text += f". {adjustments}"

    print(f"  Task {request.id[:8]}... | found {len(travel_summaries)} travel paths")

    return TaskSendResponse(
        id=request.id,
        status=TaskStatus(state=TaskState.COMPLETED),
        messages=[make_agent_message(
            text=text,
            data={
                "travel_paths": travel_summaries,
                "count": len(travel_summaries),
                "filters": {
                    "to_city": to_city,
                    "to_state": to_state,
                    "from_city": from_city,
                    "from_state": from_state,
                    "avg_hotel_per_night": avg_hotel_per_night,
                    "travel_time_hours": travel_time_hours,
                    "upcoming_events": upcoming_events,
                    "peak_season": peak_season
                },
                # "adjustments": adjustments,
            },
        )],
    )


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=5003)
