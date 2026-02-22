import sys
import pandas as pd
import numpy as np

def topsis(input_file, weights, impacts, output_file):

    data = pd.read_csv(input_file)

    numeric_data = data.iloc[:, 1:].astype(float)

    weights = list(map(float, weights.split(',')))
    impacts = impacts.split(',')

    if len(weights) != len(impacts):
        print("Weights and impacts mismatch")
        return

    # Normalize
    norm = np.sqrt((numeric_data ** 2).sum())
    normalized = numeric_data / norm

    weighted = normalized * weights

    ideal_best = []
    ideal_worst = []

    for i in range(len(impacts)):
        if impacts[i] == '+':
            ideal_best.append(weighted.iloc[:, i].max())
            ideal_worst.append(weighted.iloc[:, i].min())
        else:
            ideal_best.append(weighted.iloc[:, i].min())
            ideal_worst.append(weighted.iloc[:, i].max())

    ideal_best = np.array(ideal_best)
    ideal_worst = np.array(ideal_worst)

    s_best = np.sqrt(((weighted - ideal_best) ** 2).sum(axis=1))
    s_worst = np.sqrt(((weighted - ideal_worst) ** 2).sum(axis=1))

    score = s_worst / (s_best + s_worst)

    data["TopsisScore"] = score
    data["Rank"] = score.rank(ascending=False)

    data.to_csv(output_file, index=False)
    print("TOPSIS results saved.")

if __name__ == "__main__":
    topsis("decision_matrix.csv",
           "0.4,0.2,0.1,0.3",
           "+,-,-,-",
           "results.csv")
