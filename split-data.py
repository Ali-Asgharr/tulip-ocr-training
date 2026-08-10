import pandas as pd

# 1. Load your perfectly synced data
csv_path = r'C:\Users\ali.asghar\OneDrive - MSFT\Desktop\Tulip-Data-Training\labels.csv'
df = pd.read_csv(csv_path)

# 2. Shuffle the data randomly so the split is fair
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

# 3. Calculate the split indexes (80% Train, 10% Val, 10% Test)
total_rows = len(df)
train_end = int(0.8 * total_rows)
val_end = int(0.9 * total_rows)

# 4. Slice the data into 3 separate dataframes
train_df = df.iloc[:train_end]       # Rows 0 to 652
val_df = df.iloc[train_end:val_end]  # Rows 653 to 734
test_df = df.iloc[val_end:]          # Rows 735 to 815

# 5. Save them as new CSV files
train_df.to_csv(r'C:\Users\ali.asghar\OneDrive - MSFT\Desktop\Tulip-Data-Training\train.csv', index=False)
val_df.to_csv(r'C:\Users\ali.asghar\OneDrive - MSFT\Desktop\Tulip-Data-Training\val.csv', index=False)
test_df.to_csv(r'C:\Users\ali.asghar\OneDrive - MSFT\Desktop\Tulip-Data-Training\test.csv', index=False)

print("--- DATA SPLIT COMPLETE ---")
print(f"Training Set: {len(train_df)} rows")
print(f"Validation Set: {len(val_df)} rows")
print(f"Test Set: {len(test_df)} rows")