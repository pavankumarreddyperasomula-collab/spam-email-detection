import pandas as pd

df = pd.read_csv("data/spam.csv",encoding = "latin-1",usecols=[0,1])
df.columns = ["label","text"]

print(df.shape)
print(df["label"].value_counts())
print("Duplicates:",df.duplicated(subset="text").sum())
print(df[df["label"] == "spam"].head(5)["text"].tolist())
print(df[df["label"] == "ham"].head(5)["text"].tolist())