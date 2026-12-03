# Data

Four regression datasets from the UCI Machine Learning Repository, converted to plain comma-separated
files without a header. In every file the last column is the response and the other columns are the
features. The conversion is done by `code/prep_uci.py` from the raw UCI files; nothing else is changed.

| File | Rows x columns | Content | Source |
|---|---|---|---|
| `wine.csv` | 6497 x 12 | red wines followed by white wines; 11 physicochemical features, quality score | Cortez, Cerdeira, Almeida, Matos and Reis (2009), Wine Quality, https://doi.org/10.24432/C56S3T |
| `abalone.csv` | 4177 x 10 | two indicator columns for sex (infant, male; female is the baseline), 7 measurements, number of rings | Nash, Sellers, Talbot, Cawthorn and Ford (1994), Abalone, https://doi.org/10.24432/C55C7W |
| `concrete.csv` | 1030 x 9 | 8 mixture features, compressive strength (MPa) | Yeh (1998), Concrete Compressive Strength, https://doi.org/10.24432/C5PK67 |
| `ccpp.csv` | 9568 x 5 | temperature, exhaust vacuum, ambient pressure, relative humidity, net energy output (MW); first sheet of `Folds5x2_pp.xlsx` | Tüfekci and Kaya (2014), Combined Cycle Power Plant, https://doi.org/10.24432/C5002N |

The UCI repository lists each of the four datasets under the Creative Commons Attribution 4.0
International licence (CC BY 4.0), which allows sharing and adaptation with credit. The files here are
format conversions of the originals; please cite the sources above when you use them.

To rebuild the files from the raw downloads (needs pandas, xlrd and openpyxl):

    python code/prep_uci.py <folder with the raw UCI files> data

The folder layout that the script expects is given at the top of `code/prep_uci.py`.
