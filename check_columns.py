import pandas as pd
import numpy as np
import wbdata
from wbdata import get_dataframe

# Get World Bank data
try:
    wb_data = get_dataframe({'NY.GDP.PCAP.CD': 'gdp_per_capita', 'SP.POP.TOTL': 'population'}, convert_date=False)
    gdp_per_capita = wb_data.unstack(level=0)[('gdp_per_capita',)]
    
    # Find UK-related columns
    uk_cols = [col for col in gdp_per_capita.columns if 'kingdom' in col.lower()]
    print("UK columns:", uk_cols)
    
    us_cols = [col for col in gdp_per_capita.columns if 'state' in col.lower()]
    print("US columns:", us_cols)
    
    # Print all columns containing 'united'
    united_cols = [col for col in gdp_per_capita.columns if 'united' in col.lower()]
    print("United columns:", united_cols)
except Exception as e:
    print(f"Error: {e}")
    import traceback
    traceback.print_exc()
