import pandas as pd
d = pd.read_csv("index_split.csv")
print(d[d.filestem=="1501_0949583368_02_WRI-L2_M010"][
    ["fracture_visible","cast","metal","initial_exam","split","ed_cohort"]].to_string())