1. What we should download first
For SCBI, I would start with this minimum set:
Layer	Product	Role	First-pass status
AOP hyperspectral	DP3.30006.002	spectral state	Download
AOP RGB	DP3.30010.001	CV input / texture	Download
AOP LiDAR/CHM	DP3.30015.001	structure	Download
Plant diversity	DP1.10058.001	biodiversity response	Download
Vegetation structure	DP1.10098.001	field structural reference	Download
Eddy covariance	DP4.00200.001+	ecosystem function	Download
Flux footprint	DP4.00201.001	spatial matching	Download as part of flux bundle
Meteorology	included/associated NEON products	environmental forcing	Initially inspect
Soil moisture/temp	relevant NEON products	environmental covariates	Initially inspect


<!-- NEON maintains an official neonutilities Python package. It is specifically designed for discovering, downloading, and working with NEON data; AOP data are organized by site and year. -->