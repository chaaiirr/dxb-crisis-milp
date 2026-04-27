import os
import string
import numpy as np
import pandas as pd

# =========================
# CONFIG
# =========================
BASE_OUTPUT_DIR = "Raw"   # output directory for generated raw CSVs
SEED = 42

# Flights required per airport per day
flight_counts = {
    "DXB": {1: 700, 2: 0,   3: 0,   4: 140, 5: 140, 6: 140, 7: 280},
    "DWC": {1: 210, 2: 210, 3: 210, 4: 210, 5: 210, 6: 210, 7: 210},
    "AUH": {1: 420, 2: 420, 3: 420, 4: 420, 5: 420, 6: 420, 7: 420},
}

rng = np.random.default_rng(SEED)

# =========================
# HELPERS
# =========================
def slot_to_time(slot: int) -> str:
    """Convert slot index 1..288 to HH:MM, where each slot is 5 minutes."""
    minutes = (slot - 1) * 5
    hh = minutes // 60
    mm = minutes % 60
    return f"{hh:02d}:{mm:02d}"


def duration_to_type(duration: int) -> str:
    if duration <= 3:
        return "Short"
    elif duration <= 6:
        return "Medium"
    elif duration <= 12:
        return "Long"
    else:
        return "Ultra"


def generate_slots(n: int, rng: np.random.Generator) -> np.ndarray:
    """
    Generate slots 1..288 with peaks at:
    - 08:00 to 10:00  -> slots 97 to 120
    - 14:00 to 17:00  -> slots 169 to 204
    """
    slots = np.arange(1, 289)
    weights = np.ones(288, dtype=float)

    # Morning peak: 08:00-10:00
    weights[96:120] = 4.0

    # Afternoon peak: 14:00-17:00
    weights[168:204] = 5.0

    weights /= weights.sum()
    return rng.choice(slots, size=n, replace=True, p=weights)


def generate_emergency_flags(n: int, rng: np.random.Generator) -> np.ndarray:
    """
    About 1 in 30 flights should be emergency.
    Uses exactly round(n/30) emergencies.
    """
    flags = np.zeros(n, dtype=int)
    k = round(n / 30)
    if k > 0:
        idx = rng.choice(n, size=k, replace=False)
        flags[idx] = 1
    return flags


def generate_unique_ids(n: int, rng: np.random.Generator) -> list[str]:
    """Generate n globally unique IDs of the form AA123."""
    letters = string.ascii_uppercase
    all_ids = [f"{a}{b}{num:03d}" for a in letters for b in letters for num in range(1000)]

    if n > len(all_ids):
        raise ValueError(f"Requested {n} unique IDs, but only {len(all_ids)} are available.")

    selected = rng.choice(all_ids, size=n, replace=False)
    return list(selected)


def generate_day_airport_dataset(
    airport: str,
    day: int,
    n_flights: int,
    rng: np.random.Generator,
    id_list: list[str],
    id_pointer: int,
) -> tuple[pd.DataFrame, int]:
    if n_flights == 0:
        empty_df = pd.DataFrame(columns=[
            "AirlineId",
            "Day",
            "Preferred Time Window",
            "Slot",
            "Duration",
            "Capacity",
            "Type",
            "Priority",
            "Emergency",
        ])
        return empty_df, id_pointer

    ids = id_list[id_pointer:id_pointer + n_flights]
    slots = generate_slots(n_flights, rng)
    durations = rng.integers(1, 21, size=n_flights)      # 1 to 20 inclusive
    capacities = rng.integers(20, 301, size=n_flights)   # 20 to 300 inclusive
    priorities = rng.choice(
        ["Hub Carrier", "Partner Airline"],
        size=n_flights,
        p=[0.5, 0.5]
    )
    emergencies = generate_emergency_flags(n_flights, rng)

    df = pd.DataFrame({
        "AirlineId": ids,
        "Day": day,
        "Preferred Time Window": [slot_to_time(s) for s in slots],
        "Slot": slots,
        "Duration": durations,
        "Capacity": capacities,
        "Type": [duration_to_type(d) for d in durations],
        "Priority": priorities,
        "Emergency": emergencies,
    })
    # Task 2: Type-conditional fuel distributions (more realistic than uniform triangular).
    # Short-haul flights carry less reserve; ultra-long flights carry significantly more.
    # Emergency flights are low-fuel by definition — that is what makes them emergencies.
    fuel_params = {
        "Short":  (45, 60, 75),
        "Medium": (50, 72, 88),
        "Long":   (55, 78, 95),
        "Ultra":  (60, 90, 120),
    }
    types_list = [duration_to_type(d) for d in durations]
    fuel_values = [
        rng.triangular(*fuel_params[t]) for t in types_list
    ]
    # Override emergencies: 30-50 min fuel — they are low because that is why they are emergencies
    fuel_values = [
        30 + rng.uniform(0, 20) if e == 1 else f
        for f, e in zip(fuel_values, emergencies)
    ]
    df["FuelRemainingMin"] = [round(v) for v in fuel_values]
    
    # Sort by slot so the files look cleaner
    df = df.sort_values(["Slot", "AirlineId"]).reset_index(drop=True)
    return df, id_pointer + n_flights


# =========================
# GENERATE + EXPORT
# =========================
total_flights = sum(sum(day_map.values()) for day_map in flight_counts.values())
all_ids = generate_unique_ids(total_flights, rng)
id_pointer = 0

for airport, day_map in flight_counts.items():
    airport_dir = os.path.join(BASE_OUTPUT_DIR, airport)
    os.makedirs(airport_dir, exist_ok=True)

    for day in range(1, 8):
        n = day_map[day]
        df, id_pointer = generate_day_airport_dataset(airport, day, n, rng, all_ids, id_pointer)

        filename = f"{airport}Day{day}.csv"
        filepath = os.path.join(airport_dir, filename)
        df.to_csv(filepath, index=False)

        print(f"Saved: {filepath} | rows = {len(df)}")
