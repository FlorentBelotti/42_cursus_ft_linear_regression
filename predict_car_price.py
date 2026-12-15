import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from model.linear_regression_model import LinearRegressionModel
from model.model_parameter_storage import ModelParameterStorage

_PARAMETERS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model_parameters.json")


def load_model() -> LinearRegressionModel:
    storage = ModelParameterStorage()
    try:
        theta0, theta1 = storage.load(_PARAMETERS_FILE)
    except OSError as exc:
        print(f"Error: cannot read '{_PARAMETERS_FILE}': {exc.strerror}", file=sys.stderr)
        sys.exit(1)
    except (ValueError, TypeError):
        print(f"Error: '{_PARAMETERS_FILE}' is invalid, run the training again.", file=sys.stderr)
        sys.exit(1)
    return LinearRegressionModel(theta0, theta1)


def read_mileage() -> float:
    try:
        raw = input("Enter mileage (km): ")
    except (EOFError, KeyboardInterrupt):
        print("\nError: no mileage given.", file=sys.stderr)
        sys.exit(1)
    try:
        mileage = float(raw)
    except ValueError:
        print("Error: please enter a valid number.", file=sys.stderr)
        sys.exit(1)
    if not math.isfinite(mileage) or mileage < 0:
        print("Error: mileage must be a positive number.", file=sys.stderr)
        sys.exit(1)
    return mileage


def main() -> None:
    model = load_model()
    mileage = read_mileage()
    price = model.predict(mileage)
    print(f"Estimated price: {price:.2f}")


if __name__ == "__main__":
    main()
