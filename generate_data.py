import pandas as pd
import numpy as np

np.random.seed(42)
data_size = 5000

data = pd.DataFrame({
    "transaction_amount": np.random.randint(100, 50000, data_size),
    "location_change": np.random.randint(0, 2, data_size),
    "new_device": np.random.randint(0, 2, data_size),
    "transaction_velocity": np.random.randint(1, 10, data_size),
    "time_of_day": np.random.randint(0, 24, data_size)
})

data["fraud"] = (
    (data["transaction_amount"] > 30000) &
    (data["new_device"] == 1) &
    (data["transaction_velocity"] > 5)
).astype(int)

data.to_csv("transactions.csv", index=False)

print("Dataset created successfully!")
