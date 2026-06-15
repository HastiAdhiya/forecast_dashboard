# Import libraries
import pandas as pd

# Read csv file
def load_data(file_path):

    df = pd.read_csv(file_path)
    df["ds"] = pd.to_datetime(df["ds"])
    
    return df

# Check for missing dates
def check_missing_dates(df):

    date = pd.date_range(start=df["ds"].min(),end=df["ds"].max(),freq="D")
    missing_dates = date.difference(df["ds"])

    print(f"Missing date count: {len(missing_dates)}")
    print(missing_dates)
    return missing_dates

# Fill for missing dates
def fill_missing_dates(df):
    date = pd.date_range(start=df["ds"].min(),end=df["ds"].max(),freq="D")
    full_df = pd.DataFrame({"ds":date})

    df = full_df.merge(df, on="ds", how="left")

    df["y"]= df["y"].interpolate()
    df["y"] = df["y"].round().astype(int)

    return df

# Save clean data
def clean_data(df):
    df.to_csv("Final_call_data.csv", index=False)
    print("----------------Cleaned call data saved successfully-------------")

# Main function
def main():
    input_file = r"C:\Hasti\task\data\call_data.csv"
    print("Data loading----------")
    df = load_data(input_file)
    print("Actual records---------", df.head())
    print("Data shape------", df.shape)

    print("Missing values-----", df.isnull().sum())
    check_missing_dates(df)
    df = fill_missing_dates(df)
    print(df.isnull().sum())
    print(df.shape)
    clean_data(df) 

if __name__ == "__main__":
    main()