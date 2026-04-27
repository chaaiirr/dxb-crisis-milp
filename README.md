# ✈ dxb-crisis-milp

**Optimizing Flight Re-routing from Dubai International Airport During a War Period**

*Team 5 — Singapore University of Technology and Design*
*Sheil Ketan Mistry · Kavya Santosh Nair · Varsha Shivalini Govindaraju · Nicole Ann Chia*

---

## Background

In February 2026, an Iranian strike on Dubai airspace forced the sudden closure of Dubai International Airport (DXB) — one of the world's busiest aviation hubs. This project models the operational crisis that followed, simulating a **7-day disruption and recovery scenario** across three regional airports:

| Airport | Code | Role |
|---|---|---|
| Dubai International | DXB | Primary hub — partially/fully shut |
| Al Maktoum International | DWC | Diversion airport (15 min fuel burn) |
| Zayed International Abu Dhabi | AUH | Diversion airport (30 min fuel burn) |

**Day-by-day scenario:**

| Day | Situation |
|---|---|
| 1 | DXB, DWC, AUH operating normally |
| 2 | War — DXB in complete shutdown |
| 3 | War — DXB in complete shutdown |
| 4 | Recovery — DXB shutdown 14:00–18:00, flights diverted to DWC and AUH |
| 5 | Recovery — DXB shutdown 07:30–11:30, flights diverted to DWC and AUH |
| 6 | Recovery — DXB shutdown 18:00–22:00, flights diverted to DWC and AUH |
| 7 | Recovery — DXB shutdown 09:00–13:00, flights diverted to DWC and AUH |

---

## The Model

We use a **Mixed-Integer Linear Program (MILP)** solved via [HiGHS](https://highs.dev/) through Julia's [JuMP](https://jump.dev/) framework. The model reallocates over 1,200 daily flight slots across the three airports under time-dependent capacity and fuel constraints.

### Decision Variables

| Variable | Type | Meaning |
|---|---|---|
| $Y_{iat}$ | Binary | 1 if flight $i$ assigned to airport $a$ at slot $t$ |
| $Z_i$ | Binary | 1 if flight $i$ is crashed (unassignable) |
| $\sigma_{iat}$ | Continuous ≥ 0 | Fuel deficit (min) if flight $i$ assigned to airport $a$, slot $t$ |

### Objective

$$\min \sum_{i \in \mathcal{F}} \sum_{a \in \mathcal{A}} \sum_{t \in \mathcal{T}} A_{iat} \cdot Y_{iat} + \sum_{i \in \mathcal{F}} P_i^{\text{crash}} \cdot Z_i + 500 \sum_{i \in \mathcal{F}} \sum_{a \in \mathcal{A}} \sum_{t \in \mathcal{T}} \sigma_{iat} \cdot Y_{iat}$$

Minimises weighted displacement cost + crash penalties + soft fuel violation penalties (500 a.u./min).

### Constraints

| # | Constraint | Description |
|---|---|---|
| 1 | $\sum_{a,t} Y_{iat} + Z_i = 1$ | Every flight assigned or crashed |
| 2 | $\sum_i Y_{iat} \leq C_{at}$ | Per-slot runway capacity |
| 3 | $\sum_{i,t} Y_{iat} \leq \bar{C}_a$ | Total horizon capacity per airport |
| 4 | $f_i - \delta_a - 5(t-s_i) + \sigma_{iat} + M(1-Y_{iat}) \geq 30$ | Fuel reserve (Big-M soft constraint) |
| 5–7 | — | Variable domains |

### Runway Capacities (landings per 5-min slot)

| Airport | Day 1 | Days 2–3 | Days 4–6 | Day 7 |
|---|---|---|---|---|
| DXB | 6 | 0 | 2 | 4 |
| AUH | 4 | 4 | 4 | 4 |
| DWC | 2 | 2 | 2 | 2 |

### Priority Weights

Flights are weighted in the objective to protect higher-priority operations:

| Dimension | Values |
|---|---|
| Priority | Partner Airline = 2.0, Hub Carrier = 1.5, Other = 1.0 |
| Flight type | Ultra = 1.4, Long = 1.2, Medium = 1.1, Short = 1.0 |
| Emergency | Safety = 12.0, Medical = 8.0, None = 1.0 |
| Capacity | $1 + \text{seats}/200$ |

---

## Key Results (Days 1–7)

| Metric | Value |
|---|---|
| Total flights scheduled | 5,810 |
| Flights rerouted from DXB | 139 |
| Flights displaced (slot delay) | 47 |
| On-time at new airport | 92 (66.2%) |
| Total rerouting cost | 2,952.5 a.u. |
| Fuel violations (<30 min reserve) | 22 (Day 4 only) |
| Emergency flights displaced | 0 |

---

## Repository Structure

```
dxb-crisis-milp/
│
├── GenerateRawCsv.py               # Generates synthetic raw flight schedules
├── OptimiseAllAirports_fuel.ipynb  # Stage 2: per-airport slot optimisation (Julia/JuMP)
├── ReRouteOptimisation_fuel.ipynb  # Stage 3: joint MILP rerouting solver (Julia/JuMP)
├── generate_poster_graphs.py       # Generates all poster figures from final CSVs
│
├── Project.toml                    # Julia package dependencies
├── Manifest.toml                   # Julia dependency lockfile
│
├── Raw/                            # Raw synthetic schedules (pre-optimisation)
│   ├── DXB/DXBDay1–7.csv
│   ├── AUH/AUHDay1–7.csv
│   └── DWC/DWCDay1–7.csv
│
├── Optimised/                      # Per-airport optimised schedules (Stage 2 output)
│   ├── DXB/
│   ├── AUH/
│   └── DWC/
│
├── FinalOptimised/                 # Joint rerouting results (Stage 3 output)
│   ├── CombinedDay1–7.csv          # Full schedule per day (all airports merged)
│   ├── CRASHEDDay1–7.csv           # Flights declared unassignable per day
│   ├── DXB/ AUH/ DWC/              # Per-airport breakdowns
│
├── PosterGraphs/                   # Output figures used in the academic poster
│   ├── 01_flights_per_airport.png
│   ├── 02_cost_by_day.png
│   ├── 04_fuel_histogram.png
│   ├── 07_cost_by_type.png
│   └── ...
│
└── visualiser/                     # Interactive flight rerouting visualisation
    ├── dubai_multiday.html         # Animated map (Days 4–7, satellite tiles)
    ├── poster_app_v3.html          # Poster presenter with embedded live map
    └── poster.png                  # Academic poster image
```

---

## Setup

### Prerequisites

- **Julia** ≥ 1.9 — [download](https://julialang.org/downloads/)
- **Python** ≥ 3.10 — with `pandas`, `matplotlib`, `seaborn`
- **Jupyter** — for running the `.ipynb` notebooks

### 1. Install Julia dependencies

```bash
# From the repo root, open Julia and activate the project
julia --project=.
```

Then in the Julia REPL:

```julia
using Pkg
Pkg.instantiate()   # installs all packages from Project.toml / Manifest.toml
```

Key packages used: `JuMP`, `HiGHS`, `DataFrames`, `CSV`.

### 2. Install Python dependencies

```bash
pip install pandas matplotlib seaborn numpy
```

### 3. Run the pipeline

The model runs in three stages:

**Stage 1 — Generate raw schedules**
```bash
python GenerateRawCsv.py
# Output → Raw/DXB/, Raw/AUH/, Raw/DWC/
```

**Stage 2 — Per-airport slot optimisation**

Open and run all cells in `OptimiseAllAirports_fuel.ipynb`.
```
# Output → Optimised/DXB/, Optimised/AUH/, Optimised/DWC/
```

**Stage 3 — Joint rerouting MILP**

Open and run all cells in `ReRouteOptimisation_fuel.ipynb`.
Set `DAY = 4` (or 5, 6, 7) at the top of the notebook to run each recovery day.
```
# Output → FinalOptimised/CombinedDayN.csv, FinalOptimised/CRASHEDDayN.csv
```

**Generate poster graphs**
```bash
python generate_poster_graphs.py
# Output → PosterGraphs/
```

---

## Visualiser

An interactive browser-based visualisation of the rerouting decisions, built with Leaflet.js and satellite map tiles. No installation required — runs fully offline.

### Files needed (keep in the same folder)

```
visualiser/
├── dubai_multiday.html    ← animated flight map
├── poster_app_v3.html     ← poster presenter with embedded map
└── poster.png             ← your poster image
```

### Running the flight map

1. Open `visualiser/dubai_multiday.html` in **Chrome** (double-click or drag into browser)
2. Use the **Day tabs** (Day 4–7) to switch between recovery days
3. Press **Play** or adjust speed to animate rerouted flights in real time
4. Click any plane icon for flight details (fuel, priority, displacement, cost)
5. Use the **timeline scrubber** to jump to any point in the day

### Running the poster presenter

1. Open `visualiser/poster_app_v3.html` in **Chrome**
2. The poster loads automatically from `poster.png`
3. Click **⊡ White Box** to snap the live map into the poster's designated area
4. Drag edges to resize, drag the header to reposition
5. Press **E** or click **Present** to enter full presentation mode (all UI hides, map becomes interactive)
6. Press **E** or **Esc** to return to edit mode

> **Note:** Both HTML files must be in the same folder as `poster.png` and each other. Chrome may block local file access — if the map doesn't load, run a local server:
> ```bash
> cd visualiser
> python -m http.server 8000
> # then open http://localhost:8000/poster_app_v3.html
> ```

---

## Authors

**Team 5 — SUTD Engineering Systems and Design**
- Sheil Ketan Mistry
- Kavya Santosh Nair
- Varsha Shivalini Govindaraju
- Nicole Ann Chia

---

## License

For academic use only. Not licensed for commercial deployment.# dxb-crisis-milp
