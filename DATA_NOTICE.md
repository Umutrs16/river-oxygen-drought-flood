# Data notice

The code in this repository is released under the MIT License (`LICENSE`). The derived tables in `data/` and `results/` are released under the Creative Commons Attribution 4.0 International licence (CC BY 4.0), subject to the terms of the source data below. Raw service responses are not redistributed; the download scripts retrieve them from the providers.

## Sources

**U.S. Geological Survey National Water Information System.** Daily values of discharge (parameter 00060), dissolved oxygen (00300) and water temperature (00010), and instantaneous dissolved oxygen (00300), from https://waterservices.usgs.gov/. Only approved values were used. USGS data are in the U.S. public domain. Citation: U.S. Geological Survey, USGS Water Data for the Nation, https://doi.org/10.5066/F7P55KJN. Used in `data/interim/station_day.parquet`, the event, matched-pair and model-input tables, and the hourly metrics.

**Network Linked Data Index (USGS).** Basin boundaries from https://api.water.usgs.gov/nldi/. U.S. public domain. Used for basin areas and basin means.

**National Land Cover Database (USGS).** Earth Engine assets `USGS/NLCD_RELEASES/2019_REL/NLCD` and `USGS/NLCD_RELEASES/2021_REL/NLCD`. U.S. public domain. Citation: Homer et al. (2020). Used for the land-cover fractions in `data/processed/basin_year.parquet`.

**Daymet V4.** Earth Engine asset `NASA/ORNL/DAYMET_V4`, distributed by the ORNL DAAC without use restrictions. Citation: Thornton et al. (2021). Used for `data/processed/basin_day_climate.parquet`.

**ERA5-Land.** Earth Engine asset `ECMWF/ERA5_LAND/DAILY_AGGR`, produced by the Copernicus Climate Change Service. Citation: Muñoz-Sabater et al. (2021). Used for `data/processed/basin_soil_moisture.parquet`. Reuse of that table must carry this attribution:

> Contains modified Copernicus Climate Change Service information 2026. Neither the European Commission nor ECMWF is responsible for any use that may be made of the Copernicus information or data it contains.

**GAGES-II basin characteristics (USGS, 2011).** https://doi.org/10.5066/P96CPHOT. U.S. public domain. Used by `src/finish_revision.py` for the regulation terms.

**GAGES (Falcone et al., 2010).** Ecological Archives E091-045. Used by the regulation models in `src/gages_modulation.py`; the files `bas_classif.txt` and `hydromod_dams.txt` must be placed in `data/raw/gages/` by hand.

**Water Quality Portal.** Discrete water-quality samples from https://www.waterqualitydata.us/, contributed by the USGS, the U.S. Environmental Protection Agency and partner organizations. Used only in aggregated form in `results/tables/chemistry_contrasts.csv`.

**Google Earth Engine.** Basin means were computed in Earth Engine (Gorelick et al., 2017) under its terms of service. No Earth Engine credential is included.

## References

Falcone, J.A., Carlisle, D.M., Wolock, D.M., Meador, M.R., 2010. GAGES: A stream gage database for evaluating natural and altered flow conditions in the conterminous United States. Ecology 91, 621. https://doi.org/10.1890/09-0889.1

Gorelick, N., Hancher, M., Dixon, M., Ilyushchenko, S., Thau, D., Moore, R., 2017. Google Earth Engine: Planetary-scale geospatial analysis for everyone. Remote Sensing of Environment 202, 18–27. https://doi.org/10.1016/j.rse.2017.06.031

Homer, C., Dewitz, J., Jin, S., Xian, G., Costello, C., Danielson, P., et al., 2020. Conterminous United States land cover change patterns 2001–2016 from the 2016 National Land Cover Database. ISPRS Journal of Photogrammetry and Remote Sensing 162, 184–199. https://doi.org/10.1016/j.isprsjprs.2020.02.019

Muñoz-Sabater, J., Dutra, E., Agustí-Panareda, A., Albergel, C., Arduini, G., Balsamo, G., et al., 2021. ERA5-Land: a state-of-the-art global reanalysis dataset for land applications. Earth System Science Data 13, 4349–4383. https://doi.org/10.5194/essd-13-4349-2021

Thornton, P.E., Shrestha, R., Thornton, M., Kao, S.-C., Wei, Y., Wilson, B.E., 2021. Gridded daily weather data for North America with comprehensive uncertainty quantification. Scientific Data 8, 190. https://doi.org/10.1038/s41597-021-00973-0
