import pandas as pd
import matplotlib.pyplot as plt

data = pd.read_csv("results.csv")

plt.figure()
plt.bar(data["Model"], data["TopsisScore"])
plt.xticks(rotation=45)
plt.title("TOPSIS Ranking of Conversational Models")
plt.xlabel("Models")
plt.ylabel("TOPSIS Score")
plt.tight_layout()
plt.savefig("ranking_graph.png")
plt.show()
