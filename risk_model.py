import numpy as np
from scipy.special import expit

class LogisticModel:
    def __init__(self, parameters):
        self.parameters = parameters

    def predict_proba(self, frame):
        p = self.parameters
        values = frame[p["features"]].astype(float).fillna(p["medians"]).to_numpy()
        scaled = (values - p["mean"]) / p["scale"]
        risk = expit(scaled @ p["weights"] + p["intercept"])
        return np.column_stack([1 - risk, risk])
