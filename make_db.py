import sqlite3
import pandas as pd

df = pd.read_csv("spam.csv", encoding="latin-1")[["v1", "v2"]]

con = sqlite3.connect("spam.db")
df.to_sql("messages", con, if_exists="replace", index=False)
con.close()

print("Done:", len(df), "rows")