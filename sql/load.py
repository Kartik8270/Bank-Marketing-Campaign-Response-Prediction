import sqlite3

import pandas as pd


df = pd.read_csv("bank-full.csv", sep=";")
con = sqlite3.connect("bank.db")
df.to_sql("bank", con, if_exists="replace", index=False)
con.close()
