# Nearest Neighbours Generator

Command line tool to generate a set of nearest neighbours from a dataset. Returns one row per input row per neighbour. 

--input : input file name (see requirements below)
--output : output file name
--n : number of neighbours to include. These will be the _n_ closest


## Input File Format

Must contain the following fields:
- id
- phase
- easting
- northing

Example source table head:
```
id	    phase	easting	northing
2013614	Primary	533498	181201
2022019	Primary	530238	182761
2022036	Primary	524888	185067
2022065	Primary	529912	184835
2022078	Primary	528706	186594
```

## Output File Format
The output file has the same format as the existing DuckDB approach except with the addition of a `distance_away1 field (given in meters). This can be used to calculate an approximate radius to name the 'local area'.
- id
- phase
- easting
- northing
- matched_id
- distance_away
- distance_order


## Example Usage
`python nearest_neighbors.py --input matching_source_pri.csv --output nearest_neighbors_output_pri.csv --n-neighbors 5`
