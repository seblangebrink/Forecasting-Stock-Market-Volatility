import pandas as pd

# 1) Load your original file
in_file = "selections_semiannual.xlsx"           # adjust if needed
out_file = "selections_semiannual_compact.xlsx"  # new file for appendix

df = pd.read_excel(in_file)

# If the term names are in an index column called "Unnamed: 0",
# rename it to something nice like "Term".
if "Unnamed: 0" in df.columns:
    df = df.rename(columns={"Unnamed: 0": "Term"})

# 2) Rename the semiannual columns to compact headers
col_map = {
    "t_up_to_2010-12-31": "2010H2",
    "t_up_to_2011-06-30": "2011H1",
    "t_up_to_2011-12-30": "2011H2",
    "t_up_to_2012-06-29": "2012H1",
    "t_up_to_2012-12-31": "2012H2",
    "t_up_to_2013-06-28": "2013H1",
    "t_up_to_2013-12-31": "2013H2",
    "t_up_to_2014-06-30": "2014H1",
    "t_up_to_2014-12-31": "2014H2",
    "t_up_to_2015-06-30": "2015H1",
    "t_up_to_2015-12-31": "2015H2",
    "t_up_to_2016-06-30": "2016H1",
    "t_up_to_2016-12-30": "2016H2",
    "t_up_to_2017-06-30": "2017H1",
    "t_up_to_2017-12-29": "2017H2",
    "t_up_to_2018-06-29": "2018H1",
    "t_up_to_2018-12-31": "2018H2",
    "t_up_to_2019-06-28": "2019H1",
    "t_up_to_2019-12-31": "2019H2",
}

df = df.rename(columns=col_map)

# 3) Save the compact version for your appendix
df.to_excel(out_file, index=False)

print(f"Saved reformatted table to: {out_file}")
