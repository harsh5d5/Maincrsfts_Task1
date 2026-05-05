import joblib
import pandas as pd
import numpy as np

def predict_house_price():
    # Load the models
    try:
        pipeline = joblib.load('housing_pipeline.pkl')
        model = joblib.load('housing_model.pkl')
    except:
        print("Error: Could not find 'housing_pipeline.pkl' or 'housing_model.pkl'.")
        print("Please run 'task1_final.py' first to generate them.")
        return

    print("\n" + "="*40)
    print("   California House Price Predictor")
    print("="*40)
    print("Please enter the following details:")
    
    try:
        med_inc = float(input("1. Median Income (e.g., 3.5 for $35k): "))
        house_age = float(input("2. House Age: "))
        ave_rooms = float(input("3. Average Rooms: "))
        ave_bedrms = float(input("4. Average Bedrooms: "))
        population = float(input("5. Population: "))
        ave_occup = float(input("6. Average Occupancy: "))
        lat = float(input("7. Latitude: "))
        lon = float(input("8. Longitude: "))

        # Prepare input
        input_data = pd.DataFrame([[med_inc, house_age, ave_rooms, ave_bedrms, population, ave_occup, lat, lon]],
                                 columns=['MedInc', 'HouseAge', 'AveRooms', 'AveBedrms', 'Population', 'AveOccup', 'Latitude', 'Longitude'])

        # Predict
        prepared_data = pipeline.transform(input_data)
        prediction = model.predict(prepared_data)[0]

        print("\n" + "-"*40)
        print(f"PREDICTED HOUSE VALUE: ${prediction * 100000:,.2f}")
        print("-"*40)
        
    except ValueError:
        print("\nError: Invalid input. Please enter numerical values.")
    except Exception as e:
        print(f"\nAn error occurred: {e}")

if __name__ == "__main__":
    predict_house_price()
