# Data

`abalone.data` is an unmodified copy of the UCI Machine Learning Repository's Abalone dataset
(Nash, Sellers, Talbot, Cawthorn & Ford, 1994; donated 1995).

- Source: https://archive.ics.uci.edu/dataset/1/abalone
- DOI: https://doi.org/10.24432/C55C7W
- License: CC BY 4.0
- 4,177 rows, no header. Columns: Sex, Length, Diameter, Height, Whole_weight,
  Shucked_weight, Viscera_weight, Shell_weight, Rings
- Continuous values were divided by 200 by the original donors. The notebook multiplies
  them by 200 to restore millimeters and grams.

The notebook first tries to download the data with `ucimlrepo` (id=1) and falls back to
this local copy if there is no internet connection.
