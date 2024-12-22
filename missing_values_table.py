# -*- coding: utf-8 -*-
"""
Created on Wed Jun 10 00:13:27 2020

@author: ctzag
"""

# Function to calculate missing values by column
import pandas as pd

def miss_val_tbl(df):
    # Total missing values
    mis_val = df.isnull().sum()
        
    # Percentage of missing values
    mis_val_percent = 100 * df.isnull().sum() / len(df)
        
    # Make a table with the results
    mis_val_table = pd.concat([mis_val, mis_val_percent], axis=1)
        
    # Rename the columns
    mis_val_table_ren_columns = mis_val_table.rename(
        columns = {0 : 'Missing Values', 1 : '% of Total Values'})
    
    # Print some summary information
    tmp = df.shape[1] - mis_val_table_ren_columns['Missing Values'].astype(bool).sum(axis=0)
    print ("Your selected dataframe has " + str(df.shape[1]) + " columns.\n"      
            "There are " + str(tmp) +
              " columns that have missing values.")
        
    # Return the dataframe with missing information
    return mis_val_table_ren_columns

