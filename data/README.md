# Course data

All files are small, open datasets. They are loaded by the notebooks straight from this GitHub folder. They are loaded straight from this GitHub folder, so students do not need to download anything.

## camels-us/

From **CAMELS** (Catchment Attributes and Meteorology for Large-sample Studies, USA), the dataset that CAMELS-IND is modelled on.
The four-catchment subset was taken from the test data of the [NeuralHydrology](https://github.com/neuralhydrology/neuralhydrology) project (BSD 3-Clause licence).

| File | Content |
|---|---|
| `basin-01022500.csv` and three more | Daily data, 2000 to 2002 (2003 rainfall only for 01022500). Columns: Date, Rain (mm/day), Tmax and Tmin (°C), Solar (W/m²), VapourPressure (Pa), DayLength (s), Discharge (m³/s), Flow (mm/day). |
| `camels-us-attributes-671-basins.csv` | All CAMELS attribute files (topography, climate, hydrology, soil, geology, vegetation, names) joined into one table, one row per catchment |
| `attributes-readme.txt` | Original description of the attribute files |

The four catchments: 01022500 Narraguagus River at Cherryfield, Maine (574 km²); 01547700 Marsh Creek at Blanchard, Pennsylvania (114 km²); 02064000 Falling River near Naruna, Virginia (428 km²); 03015500 Brokenstraw Creek at Youngsville, Pennsylvania (785 km²).

Please cite:
- Newman, A. J., et al. (2015). Development of a large-sample watershed-scale hydrometeorological data set for the contiguous USA. *Hydrology and Earth System Sciences*, 19, 209–223.
- Addor, N., Newman, A. J., Mizukami, N., and Clark, M. P. (2017). The CAMELS data set: catchment attributes and meteorology for large-sample studies. *Hydrology and Earth System Sciences*, 21, 5293–5313.

## knmi-debilt/

`debilt-rain-evaporation-1980-2020.csv`: daily rainfall (Rain, mm) and reference evaporation (Evaporation, mm) at De Bilt, the Netherlands (KNMI station 260), 2 January 1980 to 28 March 2020.
Source: Royal Netherlands Meteorological Institute (KNMI), via the example data of the [Pastas](https://github.com/pastas/pastas) project (MIT licence).

## groundwater/

`groundwater-head-rain-evaporation.csv`: groundwater level (Head, m, about every two weeks, 1985 to 2015) with daily rainfall (Rain, mm) and evaporation (Evaporation, mm), 1980 to 2016, for an observation well in the Netherlands.
Source: example data of the [Pastas](https://github.com/pastas/pastas) project (MIT licence). Rainfall and evaporation were changed from m/day to mm/day.
Please cite: Collenteur, R. A., et al. (2019). Pastas: open source software for the analysis of groundwater time series. *Groundwater*, 57(6), 877–885.

## Indian data (not included)

- **CAMELS-IND**: Mangukiya, N. K., et al. (2025). CAMELS-IND: hydrometeorological time series and catchment attributes for 228 catchments in Peninsular India. *Earth System Science Data*, 17, 461–491. Data: <https://doi.org/10.5281/zenodo.14005378> (access by request on Zenodo).
- **IMD gridded rainfall** (0.25°, 1901 onwards): India Meteorological Department, Pune. Downloaded in Lesson 13 with the `imdlib` package.

## River Nile at Aswan (not stored here)

Annual flow volume (10⁸ m³), 1871–1970, bundled with the `statsmodels` package (`sm.datasets.nile`). Source: Cobb (1978); a classic dataset for change-point analysis.
