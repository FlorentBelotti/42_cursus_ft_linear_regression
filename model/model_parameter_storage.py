import json
import math
import os


class ModelParameterStorage:
    def save(self, filepath: str, theta0: float, theta1: float) -> None:
        with open(filepath, "w") as f:
            json.dump({"theta0": theta0, "theta1": theta1}, f)

    def load(self, filepath: str) -> tuple[float, float]:
        if not os.path.exists(filepath):
            return 0.0, 0.0
        with open(filepath) as f:
            data = json.load(f)
        if not isinstance(data, dict) or "theta0" not in data or "theta1" not in data:
            raise ValueError("missing theta0 or theta1")
        theta0 = float(data["theta0"])
        theta1 = float(data["theta1"])
        if not math.isfinite(theta0) or not math.isfinite(theta1):
            raise ValueError("theta0 and theta1 must be finite numbers")
        return theta0, theta1
