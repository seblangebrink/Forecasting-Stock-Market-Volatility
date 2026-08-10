import pandas as pd 

df = pd.read_parquet("global_full_coverage_factors.parquet")

df.to_csv("global_full_coverage_factors.xlsx", index=False)

df.to_excel("global_full_coverage_factors.xlsx", index=False)