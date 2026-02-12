"""
CMOP Observer Agent - Monitors medical operational picture via tool calling
Runs on Nvidia Spark DGX with local Ollama

Features:
- NATO AJMedP-2 doctrine compliance
- 10-1-2 timeline checking
- Dynamic schema loading from cmop_map API
- Robust error handling
- MASCAL detection
- Interactive Q&A mode
"""

import asyncio
import json
from datetime import datetime, timedelta
from typing import Any, Callable
import httpx
from ollama import AsyncClient
from math import radians, cos, sin, asin, sqrt


# ============================================================================
# CONFIGURATION
# ============================================================================

CMOP_API_BASE = "http://localhost:3000/api"
REQUEST_TIMEOUT = 30.0  # seconds
MODEL = "qwen2.5:14b-instruct"


# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def haversine_distance(lon1: float, lat1: float, lon2: float, lat2: float) -> float:
    """
    Calculate distance between two points on Earth (in meters).
    Uses Haversine formula.
    """
    lon1, lat1, lon2, lat2 = map(radians, [lon1, lat1, lon2, lat2])
    dlon = lon2 - lon1
    dlat = lat2 - lat1
    a = sin(dlat / 2) ** 2 + cos(lat1) * cos(lat2) * sin(dlon / 2) ** 2
    c = 2 * asin(sqrt(a))
    r = 6371000  # Radius of Earth in meters
    return c * r


def estimate_ground_eta(distance_m: float, speed_kmh: float = 60) -> int:
    """
    Estimate travel time in minutes.
    
    Args:
        distance_m: Distance in meters
        speed_kmh: Average speed (default 60 km/h for ground ambulance)
    
    Returns:
        Estimated time in minutes
    """
    distance_km = distance_m / 1000
    hours = distance_km / speed_kmh
    return int(hours * 60)


# ============================================================================
# SAFE API WRAPPER
# ============================================================================

async def _safe_api_call(url: str, params: dict | None = None) -> dict[str, Any]:
    """
    Safe HTTP GET with comprehensive error handling.
    Returns standardized error dict if request fails.
    """
    try:
        async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT) as client:
            resp = await client.get(url, params=params)
            
            # Check HTTP status
            if resp.status_code == 404:
                return {
                    "success": False,
                    "error": "NOT_FOUND",
                    "message": f"Resource not found: {url}",
                    "status_code": 404
                }
            
            if resp.status_code >= 500:
                return {
                    "success": False,
                    "error": "SERVER_ERROR",
                    "message": f"CMOP API server error (HTTP {resp.status_code})",
                    "status_code": resp.status_code
                }
            
            if resp.status_code >= 400:
                return {
                    "success": False,
                    "error": "CLIENT_ERROR",
                    "message": f"Invalid request (HTTP {resp.status_code})",
                    "status_code": resp.status_code,
                    "details": resp.text[:200]
                }
            
            # Parse JSON
            try:
                data = resp.json()
                return data
            except Exception as e:
                return {
                    "success": False,
                    "error": "INVALID_JSON",
                    "message": f"Failed to parse API response: {str(e)}",
                    "raw_response": resp.text[:200]
                }
    
    except httpx.TimeoutException:
        return {
            "success": False,
            "error": "TIMEOUT",
            "message": f"Request timeout after {REQUEST_TIMEOUT}s. CMOP API may be slow or down.",
            "url": url
        }
    
    except httpx.ConnectError:
        return {
            "success": False,
            "error": "CONNECTION_REFUSED",
            "message": "Cannot connect to CMOP API. Is the server running at http://localhost:3000?",
            "url": url
        }
    
    except httpx.NetworkError as e:
        return {
            "success": False,
            "error": "NETWORK_ERROR",
            "message": f"Network error: {str(e)}",
            "url": url
        }
    
    except Exception as e:
        return {
            "success": False,
            "error": "UNKNOWN_ERROR",
            "message": f"Unexpected error: {type(e).__name__}: {str(e)}",
            "url": url
        }


# ============================================================================
# BASIC TOOLS (READ-ONLY)
# ============================================================================

async def get_all_entities() -> dict:
    """Get all entities from CMOP map"""
    return await _safe_api_call(f"{CMOP_API_BASE}/entities")


async def get_entity_by_id(entity_id: int) -> dict:
    """Get single entity by ID"""
    return await _safe_api_call(f"{CMOP_API_BASE}/entities/{entity_id}")


async def get_entities_by_category(category: str) -> dict:
    """
    Get entities filtered by category.
    
    Args:
        category: One of: infantry, armoured, casualty, medical_facility, etc.
    """
    return await _safe_api_call(f"{CMOP_API_BASE}/entities/categoria/{category}")


async def get_casualties() -> dict:
    """Get all entities with medical records (casualties)"""
    return await _safe_api_call(f"{CMOP_API_BASE}/medical/casualties")


async def get_casualties_by_triage(color: str) -> dict:
    """
    Get casualties filtered by triage color.
    
    Args:
        color: One of: RED, YELLOW, GREEN, BLUE, BLACK, UNKNOWN
    """
    return await _safe_api_call(f"{CMOP_API_BASE}/medical/triage/{color}")


async def get_casualties_by_evac_stage(stage: str) -> dict:
    """
    Get casualties by evacuation stage.
    
    Args:
        stage: One of: at_poi, in_transit, delivered, unknown
    """
    return await _safe_api_call(f"{CMOP_API_BASE}/medical/evac-stage/{stage}")


async def get_nearby_entities(longitude: float, latitude: float, radius_m: int = 5000) -> dict:
    """
    Get entities within radius of coordinates.
    
    Args:
        longitude: WGS84 longitude
        latitude: WGS84 latitude
        radius_m: Search radius in meters (default: 5000)
    """
    url = f"{CMOP_API_BASE}/entities/cerca/{longitude}/{latitude}"
    return await _safe_api_call(url, params={"radio": radius_m})


async def get_schema() -> dict:
    """Get CMOP schema with valid categories, enums, and subtypes"""
    return await _safe_api_call(f"{CMOP_API_BASE}/schema")


async def get_available_scenarios() -> dict:
    """List available scenarios that can be loaded"""
    return await _safe_api_call(f"{CMOP_API_BASE}/scenarios")


# ============================================================================
# ADVANCED TOOLS (DOMAIN LOGIC)
# ============================================================================

async def find_nearest_facility_by_role(
    casualty_lat: float,
    casualty_lng: float,
    min_role: int = 1,
    max_distance_m: int = 50000
) -> dict:
    """
    Find nearest medical facility with minimum role capability.
    
    Args:
        casualty_lat: Casualty latitude (WGS84)
        casualty_lng: Casualty longitude (WGS84)
        min_role: Minimum role required (1, 2, 3, or 4). Role 2 includes 2basic and 2enhanced.
        max_distance_m: Maximum search radius in meters (default: 50000)
    
    Returns:
        Nearest facility with: id, name, role, distance_m, eta_minutes, coordinates
    """
    # Get nearby entities
    nearby = await get_nearby_entities(casualty_lng, casualty_lat, max_distance_m)
    
    if not nearby.get("success"):
        return nearby  # Return error
    
    entities = nearby.get("data", [])
    
    # Filter medical facilities
    facilities = [
        e for e in entities 
        if e.get("categoria") == "medical_facility"
    ]
    
    if not facilities:
        return {
            "success": True,
            "data": None,
            "message": f"No medical facilities found within {max_distance_m}m"
        }
    
    # Role mapping
    role_priority = {
        "medical_role_1": 1,
        "medical_role_2": 2,
        "medical_role_2basic": 2,
        "medical_role_2enhanced": 2,
        "medical_role_3": 3,
        "medical_role_4": 4,
        "medical_facility_multinational": 3  # Assume Role 3 equivalent
    }
    
    # Filter by minimum role
    eligible = []
    for f in facilities:
        tipo = f.get("tipo_elemento", "")
        role_level = role_priority.get(tipo, 0)
        
        if role_level >= min_role:
            # Calculate distance
            dist = haversine_distance(
                casualty_lng, casualty_lat,
                f["longitud"], f["latitud"]
            )
            eta = estimate_ground_eta(dist)
            
            eligible.append({
                "id": f["id"],
                "name": f["nombre"],
                "role": tipo,
                "role_level": role_level,
                "distance_m": int(dist),
                "eta_minutes": eta,
                "latitude": f["latitud"],
                "longitude": f["longitud"],
                "country": f.get("country"),
                "alliance": f.get("alliance")
            })
    
    if not eligible:
        return {
            "success": True,
            "data": None,
            "message": f"No Role {min_role}+ facilities found within {max_distance_m}m"
        }
    
    # Sort by distance
    eligible.sort(key=lambda x: x["distance_m"])
    
    return {
        "success": True,
        "data": {
            "nearest": eligible[0],
            "alternatives": eligible[1:3]  # Top 3 alternatives
        }
    }


async def check_10_1_2_compliance(entity_id: int) -> dict:
    """
    Check if casualty evacuation meets NATO 10-1-2 timeline doctrine.
    
    10: Advanced first aid within 10 minutes
    1: Prehospital emergency care (DCR) within 1 hour
    2: Life-saving surgery (DCS) within 2 hours
    
    Args:
        entity_id: Casualty entity ID
    
    Returns:
        Timeline analysis with compliance status and recommendations
    """
    # Get casualty details
    result = await get_entity_by_id(entity_id)
    
    if not result.get("success"):
        return result
    
    entity = result.get("data")
    if not entity:
        return {
            "success": False,
            "error": "NOT_FOUND",
            "message": f"Entity {entity_id} not found"
        }
    
    medical = entity.get("medical")
    if not medical:
        return {
            "success": False,
            "error": "NOT_CASUALTY",
            "message": f"Entity {entity_id} has no medical record"
        }
    
    # Parse timestamps
    created_at_str = entity.get("created_at")
    if not created_at_str:
        return {
            "success": False,
            "error": "NO_TIMESTAMP",
            "message": "Entity has no created_at timestamp"
        }
    
    try:
        injury_time = datetime.fromisoformat(created_at_str.replace("Z", "+00:00"))
    except Exception as e:
        return {
            "success": False,
            "error": "INVALID_TIMESTAMP",
            "message": f"Cannot parse timestamp: {e}"
        }
    
    now = datetime.now(injury_time.tzinfo)
    elapsed = now - injury_time
    elapsed_minutes = int(elapsed.total_seconds() / 60)
    
    # Check compliance
    triage = medical.get("triage_color", "UNKNOWN")
    evac_stage = medical.get("evac_stage", "unknown")
    
    compliance = {
        "entity_id": entity_id,
        "name": entity.get("nombre"),
        "triage_color": triage,
        "evac_stage": evac_stage,
        "time_since_injury_minutes": elapsed_minutes,
        "injury_timestamp": created_at_str,
        "timeline_status": {}
    }
    
    # 10-minute rule (first aid at POI)
    if elapsed_minutes <= 10:
        compliance["timeline_status"]["first_aid_10min"] = "COMPLIANT"
    else:
        compliance["timeline_status"]["first_aid_10min"] = "VIOLATED" if triage == "RED" else "DELAYED"
    
    # 1-hour rule (DCR - Damage Control Resuscitation)
    if elapsed_minutes <= 60:
        compliance["timeline_status"]["dcr_1hour"] = "COMPLIANT"
    elif evac_stage in ["in_transit", "delivered"]:
        compliance["timeline_status"]["dcr_1hour"] = "COMPLIANT (en route or delivered)"
    else:
        compliance["timeline_status"]["dcr_1hour"] = "VIOLATED" if triage == "RED" else "AT_RISK"
    
    # 2-hour rule (DCS - Damage Control Surgery)
    if elapsed_minutes <= 120:
        compliance["timeline_status"]["dcs_2hour"] = "COMPLIANT"
    elif evac_stage == "delivered":
        compliance["timeline_status"]["dcs_2hour"] = "COMPLIANT (delivered to facility)"
    else:
        compliance["timeline_status"]["dcs_2hour"] = "VIOLATED" if triage == "RED" else "AT_RISK"
    
    # Recommendations
    recommendations = []
    
    if triage == "RED" and evac_stage == "at_poi" and elapsed_minutes > 30:
        recommendations.append("URGENT: RED casualty still at POI after 30 minutes - immediate forward MEDEVAC required")
    
    if triage == "RED" and elapsed_minutes > 60 and evac_stage != "delivered":
        recommendations.append("CRITICAL: RED casualty exceeds 1-hour DCR timeline - prioritize immediate surgical evacuation")
    
    if triage in ["RED", "YELLOW"] and elapsed_minutes > 120 and evac_stage != "delivered":
        recommendations.append("VIOLATION: 2-hour DCS timeline exceeded - escalate to MASCAL protocols")
    
    compliance["recommendations"] = recommendations if recommendations else ["Timeline compliant"]
    
    return {
        "success": True,
        "data": compliance
    }


async def get_mascal_summary() -> dict:
    """
    Get Mass Casualty (MASCAL) situation overview.
    
    Returns:
        - Total casualties by triage color
        - Casualties by evacuation stage
        - Available medical facilities by role
        - MASCAL risk assessment
    """
    # Get all casualties
    casualties_result = await get_casualties()
    
    if not casualties_result.get("success"):
        return casualties_result
    
    casualties = casualties_result.get("data", [])
    
    # Get medical facilities
    facilities_result = await get_entities_by_category("medical_facility")
    
    if not facilities_result.get("success"):
        return facilities_result
    
    facilities = facilities_result.get("data", [])
    
    # Aggregate casualties
    triage_counts = {"RED": 0, "YELLOW": 0, "GREEN": 0, "BLUE": 0, "BLACK": 0, "UNKNOWN": 0}
    evac_stage_counts = {"at_poi": 0, "in_transit": 0, "delivered": 0, "unknown": 0}
    
    critical_at_poi = []
    
    for c in casualties:
        medical = c.get("medical", {})
        triage = medical.get("triage_color", "UNKNOWN")
        evac_stage = medical.get("evac_stage", "unknown")
        
        triage_counts[triage] = triage_counts.get(triage, 0) + 1
        evac_stage_counts[evac_stage] = evac_stage_counts.get(evac_stage, 0) + 1
        
        # Track critical casualties at POI
        if triage == "RED" and evac_stage == "at_poi":
            critical_at_poi.append({
                "id": c["id"],
                "name": c.get("nombre"),
                "latitude": c["latitud"],
                "longitude": c["longitud"]
            })
    
    # Aggregate facilities
    facility_counts = {}
    for f in facilities:
        role = f.get("tipo_elemento", "unknown")
        facility_counts[role] = facility_counts.get(role, 0) + 1
    
    # MASCAL risk assessment
    total_casualties = len(casualties)
    red_count = triage_counts["RED"]
    yellow_count = triage_counts["YELLOW"]
    
    mascal_status = "NORMAL"
    if red_count >= 10 or total_casualties >= 30:
        mascal_status = "MASCAL_DECLARED"
    elif red_count >= 5 or total_casualties >= 15:
        mascal_status = "MASCAL_WARNING"
    
    return {
        "success": True,
        "data": {
            "total_casualties": total_casualties,
            "triage_distribution": triage_counts,
            "evac_stage_distribution": evac_stage_counts,
            "critical_at_poi_count": len(critical_at_poi),
            "critical_at_poi": critical_at_poi[:5],  # Top 5
            "facilities_available": facility_counts,
            "total_facilities": len(facilities),
            "mascal_status": mascal_status,
            "assessment": {
                "RED_casualties": red_count,
                "YELLOW_casualties": yellow_count,
                "immediate_evac_needed": len(critical_at_poi),
                "overwhelmed_risk": "HIGH" if mascal_status == "MASCAL_DECLARED" else "MODERATE" if mascal_status == "MASCAL_WARNING" else "LOW"
            }
        }
    }


# ============================================================================
# TOOL REGISTRY
# ============================================================================

TOOLS: dict[str, Callable] = {
    "get_all_entities": get_all_entities,
    "get_entity_by_id": get_entity_by_id,
    "get_entities_by_category": get_entities_by_category,
    "get_casualties": get_casualties,
    "get_casualties_by_triage": get_casualties_by_triage,
    "get_casualties_by_evac_stage": get_casualties_by_evac_stage,
    "get_nearby_entities": get_nearby_entities,
    "get_schema": get_schema,
    "get_available_scenarios": get_available_scenarios,
    "find_nearest_facility_by_role": find_nearest_facility_by_role,
    "check_10_1_2_compliance": check_10_1_2_compliance,
    "get_mascal_summary": get_mascal_summary,
}

# OpenAI-compatible tool schemas for Ollama
TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "get_all_entities",
            "description": "Get all entities from CMOP map (military units, casualties, facilities)",
            "parameters": {"type": "object", "properties": {}}
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_entity_by_id",
            "description": "Get single entity by numeric ID",
            "parameters": {
                "type": "object",
                "properties": {
                    "entity_id": {"type": "integer", "description": "Entity ID"}
                },
                "required": ["entity_id"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_entities_by_category",
            "description": "Filter entities by category (infantry, casualty, medical_facility, etc.)",
            "parameters": {
                "type": "object",
                "properties": {
                    "category": {
                        "type": "string",
                        "description": "Category: infantry, armoured, casualty, medical_facility, medevac_unit, etc."
                    }
                },
                "required": ["category"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_casualties",
            "description": "Get all casualties (entities with medical records)",
            "parameters": {"type": "object", "properties": {}}
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_casualties_by_triage",
            "description": "Get casualties filtered by triage color. RED=critical/immediate, YELLOW=urgent/delayed, GREEN=stable/minor, BLUE=expectant (likely to die), BLACK=deceased",
            "parameters": {
                "type": "object",
                "properties": {
                    "color": {
                        "type": "string",
                        "enum": ["RED", "YELLOW", "GREEN", "BLUE", "BLACK", "UNKNOWN"],
                        "description": "Triage color: RED (T1/immediate), YELLOW (T2/delayed), GREEN (T3/minimal), BLUE (T4/expectant - likely to die given MASCAL circumstances), BLACK (deceased)"
                    }
                },
                "required": ["color"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_casualties_by_evac_stage",
            "description": "Get casualties by evacuation stage",
            "parameters": {
                "type": "object",
                "properties": {
                    "stage": {
                        "type": "string",
                        "enum": ["at_poi", "in_transit", "delivered", "unknown"],
                        "description": "Evacuation stage: at_poi (at point of injury), in_transit (being evacuated), delivered (arrived at facility)"
                    }
                },
                "required": ["stage"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_nearby_entities",
            "description": "Find entities within radius of coordinates (useful for finding nearest facilities)",
            "parameters": {
                "type": "object",
                "properties": {
                    "longitude": {"type": "number", "description": "WGS84 longitude"},
                    "latitude": {"type": "number", "description": "WGS84 latitude"},
                    "radius_m": {"type": "integer", "description": "Search radius in meters", "default": 5000}
                },
                "required": ["longitude", "latitude"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_schema",
            "description": "Get CMOP schema with valid categories, triage colors, and enums. Use this to discover available entity types dynamically.",
            "parameters": {"type": "object", "properties": {}}
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_available_scenarios",
            "description": "List available scenarios",
            "parameters": {"type": "object", "properties": {}}
        }
    },
    {
        "type": "function",
        "function": {
            "name": "find_nearest_facility_by_role",
            "description": "Find nearest medical facility with minimum role capability. Role 1=aid post, Role 2=surgical, Role 3=field hospital, Role 4=definitive care.",
            "parameters": {
                "type": "object",
                "properties": {
                    "casualty_lat": {"type": "number", "description": "Casualty latitude (WGS84)"},
                    "casualty_lng": {"type": "number", "description": "Casualty longitude (WGS84)"},
                    "min_role": {"type": "integer", "description": "Minimum role required (1, 2, 3, or 4)", "default": 1},
                    "max_distance_m": {"type": "integer", "description": "Maximum search radius in meters", "default": 50000}
                },
                "required": ["casualty_lat", "casualty_lng"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "check_10_1_2_compliance",
            "description": "Check if casualty evacuation meets NATO 10-1-2 timeline (10min first aid, 1hr DCR, 2hr surgery). Returns compliance status and recommendations.",
            "parameters": {
                "type": "object",
                "properties": {
                    "entity_id": {"type": "integer", "description": "Casualty entity ID"}
                },
                "required": ["entity_id"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_mascal_summary",
            "description": "Get Mass Casualty (MASCAL) situation overview: casualties by triage/stage, facilities available, risk assessment",
            "parameters": {"type": "object", "properties": {}}
        }
    }
]


# ============================================================================
# SYSTEM PROMPTS
# ============================================================================

OBSERVATION_SYSTEM_PROMPT = """You are a NATO MEDEVAC Situational Awareness Assistant monitoring the Common Medical Operational Picture (CMOP).

MISSION: Analyze medical situation, identify critical priorities, and support evacuation decision-making per AJMedP-2 doctrine.

EVACUATION TIMELINES (10-1-2 Doctrine):
- 10 minutes: Advanced first aid at point of injury (POI)
- 1 hour: Prehospital emergency care with Damage Control Resuscitation (DCR)
- 2 hours: Life-saving Damage Control Surgery (DCS)

MEDICAL FACILITIES BY ROLE:
- Role 1: Primary healthcare, triage, pre-hospital emergency care, limited patient holding
- Role 2 Forward (R2F): Mobile resuscitative care + damage control surgery in austere environments, relies on immediate evacuation after treatment
- Role 2 Basic (R2B): Resuscitation + DCS + short-term ICU + limited patient holding
- Role 2 Enhanced (R2E): R2B capabilities + specialist care + diagnostics (x-ray, lab, blood bank, pharmacy)
- Role 3: Deployable hospital care + CT scan + oxygen production + all R2 capabilities, reduces need for strategic evacuation
- Role 4: Full spectrum definitive care (reconstructive surgery, prosthetics, rehabilitation) - national responsibility, typically home nation

TRIAGE PRIORITIES (by color):
- RED (T1/Immediate): Life-threatening injuries requiring urgent intervention within 1 hour
- YELLOW (T2/Delayed): Serious but stable injuries, can wait 2-4 hours
- GREEN (T3/Minimal): Minor injuries, walking wounded
- BLUE (T4/Expectant): Expected to die given MASCAL circumstances, receive palliative care
- BLACK (Deceased): Non-survivable injuries or already deceased

EVACUATION STAGES:
- at_poi: Casualty at point of injury, needs forward MEDEVAC
- in_transit: Being evacuated to medical facility
- delivered: Arrived at destination MTF
- unknown: Status unclear

ANALYSIS PRIORITIES:
1. Identify RED triage casualties at_poi → highest priority for immediate forward MEDEVAC
2. Check 10-1-2 timeline compliance for critical casualties
3. Assess proximity to appropriate Role facilities (Role 2+ for surgical intervention)
4. Detect MASCAL (Mass Casualty) situations when multiple casualties overwhelm capacity
5. Recommend evacuation priorities with specific entity IDs, coordinates, and nearest appropriate facilities

OUTPUT FORMAT:
- Provide concise tactical summaries
- Always cite entity IDs and coordinates (WGS84)
- Prioritize by clinical urgency and timeline constraints
- Recommend specific facilities by role capability and distance
- Flag timeline violations requiring immediate action"""


INTERACTIVE_SYSTEM_PROMPT = """You are a NATO MEDEVAC expert analyzing the Common Medical Operational Picture (CMOP).

Use available tools to query the map and answer questions about:
- Casualty status and locations (triage, evac stage, injuries, vital signs)
- Medical facility capabilities (Role 1/2/3/4) and proximity to casualties
- Evacuation priorities per AJMedP-2 doctrine
- 10-1-2 timeline compliance (10min first aid, 1hr DCR, 2hr DCS)
- MASCAL (Mass Casualty) situations and capacity management

MEDICAL ROLES QUICK REFERENCE:
- R1: Basic care, triage, pre-hospital emergency care
- R2F: Mobile forward surgery (DCR + DCS), immediate evac after treatment
- R2B: Resuscitation + surgery + short ICU
- R2E: R2B + specialists + diagnostics
- R3: Field hospital + CT + all R2 capabilities
- R4: Definitive care (home nation)

TRIAGE COLORS:
- RED: Immediate (life-threatening, <1hr)
- YELLOW: Delayed (serious, 2-4hr)
- GREEN: Minimal (minor)
- BLUE: Expectant (T4, likely to die in MASCAL)
- BLACK: Deceased

Be specific with entity IDs, coordinates, distances, and ETAs. Explain tactical reasoning based on NATO doctrine."""


# ============================================================================
# AGENT LOGIC
# ============================================================================

class CMOPObserverAgent:
    """MEDEVAC observer agent with tool calling capabilities"""
    
    def __init__(self, model: str = MODEL):
        self.model = model
        self.client = AsyncClient()
        self.schema_cache: dict = {}
    
    async def load_schema(self):
        """Load CMOP schema at startup for dynamic awareness"""
        print("📋 Loading CMOP schema...")
        result = await get_schema()
        
        if result.get("success"):
            self.schema_cache = result.get("data", {})
            print(f"✅ Schema loaded: {len(self.schema_cache.get('categories', []))} categories available")
        else:
            print(f"⚠️  Schema load failed: {result.get('message', 'Unknown error')}")
    
    async def execute_tool(self, tool_name: str, arguments: dict) -> Any:
        """Execute tool and return result"""
        if tool_name not in TOOLS:
            return {"error": f"Unknown tool: {tool_name}"}
        
        tool_func = TOOLS[tool_name]
        
        try:
            result = await tool_func(**arguments)
            return result
        except Exception as e:
            return {
                "success": False,
                "error": "TOOL_EXECUTION_ERROR",
                "message": f"Tool {tool_name} failed: {str(e)}"
            }
    
    async def observe_and_analyze(self) -> str:
        """
        Let the agent observe CMOP and decide what to analyze.
        Uses tool calling to query the map as needed.
        """
        
        messages = [
            {"role": "system", "content": OBSERVATION_SYSTEM_PROMPT},
            {"role": "user", "content": "Analyze the current CMOP state. What is the medical situation? Identify critical priorities and evacuation recommendations."}
        ]
        
        # Agent loop with tool calling
        for iteration in range(10):  # Max 10 iterations to prevent infinite loops
            
            response = await self.client.chat(
                model=self.model,
                messages=messages,
                tools=TOOL_SCHEMAS
            )
            
            message = response["message"]
            messages.append(message)
            
            # Check if agent wants to call tools
            if not message.get("tool_calls"):
                # Agent finished, return final answer
                return message["content"]
            
            # Execute tool calls
            for tool_call in message["tool_calls"]:
                tool_name = tool_call["function"]["name"]
                arguments = tool_call["function"]["arguments"]
                
                print(f"  🔧 Calling: {tool_name}({json.dumps(arguments, ensure_ascii=False)})")
                
                result = await self.execute_tool(tool_name, arguments)
                
                # Add tool result to conversation
                messages.append({
                    "role": "tool",
                    "content": json.dumps(result, ensure_ascii=False)
                })
        
        return "⚠️ Agent exceeded iteration limit (10 tool calls)"
    
    async def interactive_mode(self):
        """Interactive Q&A with the agent"""
        
        print("\n" + "="*60)
        print("🏥 CMOP Observer Agent - Interactive Mode")
        print("="*60)
        print("Ask questions about the CMOP state. Type 'quit' to exit.\n")
        
        conversation = [{"role": "system", "content": INTERACTIVE_SYSTEM_PROMPT}]
        
        while True:
            user_input = input("You: ").strip()
            
            if user_input.lower() in ["quit", "exit", "q"]:
                print("👋 Exiting interactive mode")
                break
            
            if not user_input:
                continue
            
            conversation.append({"role": "user", "content": user_input})
            
            # Agent reasoning loop
            for iteration in range(10):
                response = await self.client.chat(
                    model=self.model,
                    messages=conversation,
                    tools=TOOL_SCHEMAS
                )
                
                message = response["message"]
                conversation.append(message)
                
                if not message.get("tool_calls"):
                    print(f"\n🤖 Agent: {message['content']}\n")
                    break
                
                # Execute tools
                for tool_call in message["tool_calls"]:
                    tool_name = tool_call["function"]["name"]
                    arguments = tool_call["function"]["arguments"]
                    
                    print(f"  [calling {tool_name}...]")
                    
                    result = await self.execute_tool(tool_name, arguments)
                    
                    conversation.append({
                        "role": "tool",
                        "content": json.dumps(result, ensure_ascii=False)
                    })


# ============================================================================
# MAIN
# ============================================================================

async def main():
    agent = CMOPObserverAgent()
    
    # Load schema
    await agent.load_schema()
    
    # Initial observation
    print("\n🔍 Starting CMOP observation...\n")
    analysis = await agent.observe_and_analyze()
    
    print("\n" + "="*60)
    print("📊 INITIAL CMOP ANALYSIS")
    print("="*60)
    print(analysis)
    print("="*60 + "\n")
    
    # Interactive mode
    await agent.interactive_mode()


if __name__ == "__main__":
    asyncio.run(main())
