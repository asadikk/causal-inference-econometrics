# Did E-Scooters Take Riders from Divvy? Re-estimating Chicago's 2019 Pilot

A causal-inference study of whether Chicago's 2019 shared e-scooter pilot reduced ridership on Divvy, the city's docked bike share. Published studies of this pilot report Divvy losses of 7.6% to 10.2%. This project re-estimates the effect on 11.25 million Divvy trips, with a design that removes a seasonal confound the earlier estimates did not account for. The answer is about **3%**, roughly half the published figure. 

[Read the technical report (PDF)](<assets/report.pdf>)

<p align="center">
  <img src="assets/weekly_map_2019.gif" alt="Week-by-week map of Divvy ridership change in 2019 relative to 2017–18, with the scooter pilot switching on and off" width="640">
</p>

Each dot is a Divvy station, colored by its ridership in that week of 2019 relative to the same calendar week of 2017–18, net of the change at control stations. The shaded polygon is the pilot zone. The right panels show weekly scooter trips and the net change at stations inside the zone.

## The question and the design

From June 15 to October 15, 2019, ten companies ran 2,500 e-scooters inside a zone on Chicago's west and northwest sides. Divvy kept operating everywhere, so the zone boundary splits its station network into stations that had scooters nearby and stations that didn't.

The obvious comparison, stations inside versus outside the zone, has a problem. Inside stations are inland, while the stations outside are mostly downtown and along the lakefront, where summer ridership swings much harder. The inside–outside gap therefore widens every summer, scooters or not:

<p align="center">
  <img src="assets/fig_trends.png" alt="Weekly inside minus control ridership gap for 2017, 2018 and 2019, dipping every summer" width="560">
</p>

The study uses a **triple difference**. Each station's own calendar-week and weekday profile is learned from 2017–2018, and the effect is 2019's departure from that profile at inside stations, relative to the same departure at control stations:

```math
\log(1+y_{st}) = \beta_1 (\mathrm{In}_s \times \mathrm{Pilot}_t) + \beta_2 (\mathrm{In}_s \times \mathrm{Post}_t) + \alpha_{s,\mathrm{week}} + \delta_{s,\mathrm{weekday}} + \lambda_{s,\mathrm{year}} + \tau_t + \varepsilon_{st}
```

Here $y_{st}$ is the number of trips starting at station $s$ on day $t$, and $\beta_1$ is the effect during the pilot at stations inside the zone. The $\alpha$, $\delta$ and $\lambda$ terms are each station's own calendar-week, weekday and year effects, $\tau_t$ is a citywide effect for each date, and $\varepsilon_{st}$ is the error.

$\beta_2$ covers October 16 to November 30, after the scooters were removed. If scooters caused the decline, it should disappear then, which makes $\beta_2$ a **reversal test**.

The design is checked on synthetic data where the true effect is known (`src/scootdid/simulate.py`, 50 draws per scenario, with a steeper summer peak at control stations). A true effect of 0% is estimated as −0.1% on average, and a true −8% as −7.7%; the 95% intervals cover the truth in 94% and 98% of draws. The same check shows why the study uses calendar-aligned weeks. ISO week numbers drift a day or two against the calendar each year, and with no true effect they give −1.2% during the pilot and −1.6% after it. The size of that bias depends on how steep the simulated seasonality is.

## Key results

| Design | Change in Divvy trips during the pilot | 95% CI |
| --- | ---: | ---: |
| **Triple difference (main)** | **−3.2%** | −6.1% to −0.2% |
| Triple difference, Poisson model | −4.3% | −7.1% to −1.4% |
| Naive difference-in-differences, 2019 only | −7.0% | −10.1% to −3.8% |
| Placebo: fake pilot in 2018 | −1.2% | −6.0% to +3.9% |

<p align="center">
  <img src="assets/fig_specifications.png" alt="Estimates across designs" width="520">
</p>

**The published magnitude is mostly seasonality.** The naive 2019-only comparison reproduces the literature's 7–10% loss. Removing each station's normal seasonal swing cuts it to about 3%, which works out to roughly **1.5 Divvy trips lost per 100 scooter trips**. Scooters mostly added trips rather than taking them from bike share.

**The effect is real-ish but fragile.** It's significant with station-clustered errors (p = 0.039) and stable when any one of the 13 treated community areas is dropped (−2.3% to −3.7%). But inference at the level where treatment was actually assigned, 13 community areas, is only suggestive: wild cluster bootstrap p = 0.083, randomization test p = 0.088.

**It doesn't clearly reverse.** Divvy ridership inside the zone stays about 3% lower after the scooters leave, and the during and after effects can't be told apart (p = 0.52):

<p align="center">
  <img src="assets/fig_event_study.png" alt="Weekly event-study coefficients around the pilot" width="560">
</p>

**Who stopped riding matches substitution in some ways but not others:**

- Trips **under one mile fall 3.9%** and partly recover afterwards. That's the signature of substitution, since scooter trips are short.
- **Off-peak trips fall 3.2%** while weekday commute-hour trips barely move, consistent with earlier work.
- Member trips fall 4.6% and casual trips *rise* 6.6%, but **both shifts persist unchanged after the scooters left**, so they probably have another cause.
- **No dose response:** inside the zone, stations surrounded by more scooter trips didn't lose more Divvy riders.

<p align="center">
  <img src="assets/fig_outcomes.png" alt="Effects by trip type during and after the pilot" width="560">
</p>

## Reading the results

| File | Contents |
| --- | --- |
| `results/main_estimates.csv` | Every design and robustness check, with CIs, p-values, the during-vs-after test, and the wild-bootstrap p-value |
| `results/outcome_estimates.csv` | Effects by trip type: members, casual riders, distance bands, peak and off-peak |
| `results/event_study.csv` | Weekly coefficients from 10 weeks before to 23 weeks after launch |
| `results/dose_response.csv` | Effect per 100 daily scooter trips near each station |
| `results/leave_one_area_out.csv` | Main estimate with each treated community area removed |
| `results/inference.json` | Randomization-test and pre-trend p-values |
| `results/simulation.csv` | Average estimate, bias and 95% interval coverage on synthetic data with a known effect |
| `results/key_numbers.json` | Key numbers quoted in the report, computed from the estimate files above |

## Usage

From the project folder on a Mac or Linux machine with Python 3.10+, set up the environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export PYTHONPATH="$PWD/src"
```

Download the public data into `data/raw/`, keeping these file names and leaving the zip files zipped:

```bash
mkdir -p data/raw

# Divvy trip histories
for f in 2017_Q1Q2 2017_Q3Q4 2018_Q1 2018_Q2 2018_Q3 2018_Q4 \
         2019_Q1 2019_Q2 2019_Q3 2019_Q4 2020_Q1; do
  curl -fL --retry 3 -o "data/raw/Divvy_Trips_$f.zip" \
    "https://divvy-tripdata.s3.amazonaws.com/Divvy_Trips_$f.zip"
done

# City of Chicago open data
curl -fL --retry 3 -o data/raw/scooter_pilot_zone_2019.geojson \
  "https://data.cityofchicago.org/resource/w6hm-jjng.geojson"
curl -fL --retry 3 -o data/raw/community_areas.geojson \
  "https://data.cityofchicago.org/resource/igwz-8jzy.geojson"
curl -fL --retry 3 -o data/raw/escooter_trips_2019.csv \
  'https://data.cityofchicago.org/resource/2kfw-zvte.csv?$limit=3000000'
```

Then run the steps in order. The simulation is a standalone check that needs no downloaded data:

| Step | Command | Output |
| --- | --- | --- |
| Build | `python -m scootdid.build` | `data/processed/`: station locations and daily station counts |
| Estimate | `python -m scootdid.analysis` | `results/` |
| Figures | `python -m scootdid.figures` | `assets/` |
| Key numbers | `python -m scootdid.tables` | `results/key_numbers.json` |
| Simulation | `python -m scootdid.simulate` | `results/simulation.csv` |

## Data

All data is public:

- **Divvy trip histories**, 2017–2020, from Divvy's public S3 bucket: 11,250,100 trips across 626 stations.
- **E-scooter trips**, 2019 pilot, from the City of Chicago data portal: 710,839 trips.
- **Pilot-zone boundary and community areas**, from the City of Chicago data portal.

The panel covers April 1 to November 30 of 2017, 2018 and 2019. It includes 501 stations that operated in all three years: 130 inside the zone, 69 within 1 km outside it (used to test spillovers), and 302 controls.

## Limitations

- **The control stations differ geographically** from the treated ones. Station-specific seasonality removes recurring differences, but not a 2019-only shock that happened to hit the west side.
- **Divvy itself was changing** over this period, and its pricing and rebalancing decisions aren't observable.
- **Scooter locations are only known to the census tract**, so the dose-response test is coarse.
- **One city, one pilot.**

## References

1. City of Chicago, *E-Scooter Pilot Evaluation*, January 2020.
2. H. Yang et al., "Impact of e-scooter sharing on bike sharing in Chicago," *Transportation Research Part A*, 154:23–36, 2021.
3. R. Liu and U. Narang, "How e-scooters impact shared mobility and consumer safety," *Journal of Marketing*, 2025.
4. S. Meng and A. Brown, "How shared e-scooter programs affect docked bikeshare ridership in communities of concern: a tale of two cities," *Transportation*, 52(4), 2025.
