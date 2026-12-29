import pandas as pd
import numpy as np
from scipy.stats import skew
from sklearn.preprocessing import OrdinalEncoder , StandardScaler , LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor , GradientBoostingRegressor , RandomForestClassifier , GradientBoostingClassifier
from xgboost import XGBRegressor
from sklearn.metrics import r2_score , accuracy_score , classification_report

def clean_data(data , target , task):
    if (task == "Regression" and data[target].dtype == "object") or (task == "Classification" and data[target].dtype != "object"):
        return "Target Column not matched with the task you want."
    
    code = '''# Importing necessary libraries
import pandas as pd
import numpy as np
from scipy.stats import skew
from sklearn.preprocessing import OrdinalEncoder , StandardScaler , LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor , GradientBoostingRegressor , RandomForestClassifier , GradientBoostingClassifier
from xgboost import XGBRegressor
from sklearn.metrics import r2_score , accuracy_score , classification_report

data = pd.read_csv("Your Path")    # Reading the csv

data.head()    # Checking first five rows of the dataset

data.shape    # Checking the shape of the dataset

data.sample(10)    # Randomly picking up the 10 rows

data.info()    # Basic Information about the data

data.describe()    # Getting statistical summary of the dataset

'''
    for i in data.columns:
        if "Unnamed" in i:
            code += f"data.drop(['{i}'] , inplace = True , axis = 1)    # Dropping unwanted columns \n\n"
            data.drop([f'{i}'] , axis = 1 , inplace = True)

    code += "data.duplicated().sum()    # Checking if any duplicated value is present.\n\n"
    
    if data.duplicated().sum() > 0:
        code += "data.drop_duplicates(inplace = True)    # Droping the duplicate values.\n\n"
        data.drop_duplicates(inplace = True)

    null_placeholders = ["-", "?", "N/A", "NA", "" , "NaN"]
    data.replace(null_placeholders, np.nan, inplace=True)
    code += f'''null_placeholders = ["-", "?", "N/A", "NA", ""]    # Checking if null is present in the data with differet face\n\n'''
    code += f"data.replace(null_placeholders, np.nan, inplace=True)\n\n"

    object_cols = data.select_dtypes(include='object').columns
    int_like_cols = [col for col in object_cols if data[col].dropna().str.isnumeric().all()]
    if len(int_like_cols) != 0:
        data[int_like_cols] = data[int_like_cols].astype(float)
        code += f"data[{int_like_cols}] = data[{int_like_cols}].astype(float)    # Converting applicable columns to float\n\ndata.info()\n\n"

    code += "data.isna().sum()    # Checking if any null value is present \n\n" 
    flag = False
    for column in data.columns: 
        if data[column].isna().any():
            flag = True
            if data[column].dtype == 'object':  # Categorical columns
                code += f"data['{column}'].fillna('Other', inplace=True)    # Filling the null value\n\n"
                data[f'{column}'].fillna('Other' , inplace = True)
            else:  # Numerical columns
                # Check if the data is normal using skewness
                code += f"abs(skew(data['{column}'].dropna()))    # Checking for the skewness of an attribute\n\n"
                if abs(skew(data[column].dropna())) < 0.5:  # Adjust threshold as needed
                    # If normal, fill with mean
                    code += f"data['{column}'].fillna(data['{column}'].mean(), inplace=True)    # Filling the null value\n\n"
                    data[f'{column}'].fillna(data[f'{column}'].mean() , inplace = True)
                else:
                    # If not normal, fill with median
                    code += f"data['{column}'].fillna(data['{column}'].median(), inplace=True)    # Filling the null value\n\n"
                    data[f'{column}'].fillna(data[f'{column}'].median() , inplace = True)
    if flag == False:
        code += "# There are no null values present in the dataset.\n\n"
        
    if data.duplicated().sum() > 0:
        code += "data.duplicated().sum()    # Checking if any duplicate values are there after filling null values.\n\n"
        code += "data.drop_duplicates(inplace = True)    # Droping the duplicated values\n\n"
        data.drop_duplicates(inplace = True)

    for column in data.select_dtypes(include=['float', 'int']).columns:
        Q1 = data[column].quantile(0.25)
        Q3 = data[column].quantile(0.75)
        IQR = Q3 - Q1

        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR

        has_outliers = ((data[column] < lower_bound) | (data[column] > upper_bound)).any()

        if has_outliers:
            code += f"""# Dealing with outliers for the column : {column}
Q1 = data['{column}'].quantile(0.25)
Q3 = data['{column}'].quantile(0.75)

IQR = Q3 - Q1

lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR

data['{column}'] = data['{column}'].clip(lower=lower_bound, upper=upper_bound)\n\n"""
            data[column] = data[column].clip(lower=lower_bound, upper=upper_bound)

        

    xtrain , xtest , ytrain , ytest = train_test_split(data.drop([target] , axis = 1) , data[target] , test_size=0.2 , random_state=42)
    code += f"xtrain , xtest , ytrain , ytest = train_test_split(data.drop(['{target}'] , axis = 1) , data['{target}'] , test_size=0.2 , random_state=42)    # Splitting the dataset into two parts\n\n"

    categorical_cols = xtrain.select_dtypes(include=['object']).columns.tolist()
    if len(categorical_cols) != 0:
        code += f"categorical_cols = xtrain.select_dtypes(include=['object']).columns.tolist()    # Selecting the categorical columns\n\n"

        encoder = OrdinalEncoder()
        code +=  f"encoder = OrdinalEncoder()    # Initializing the ordinal encoding\n\n"
        
        encoder.fit(data[categorical_cols])
        categories = encoder.categories_
        code += f"encoder.fit(data[categorical_cols])    # Training encoder on categorical columns \n\ncategories = encoder.categories_    # Storing the categories present in each attribute\n\n"

        encoder1 = OrdinalEncoder(categories =categories , handle_unknown = 'use_encoded_value' , unknown_value=-1)
        code +=  f"encoder1 = OrdinalEncoder(categories =categories , handle_unknown = 'use_encoded_value' , unknown_value=-1)    # Initializing the ordinal encoding for converting actual data\n\n"

        xtrain[categorical_cols] = encoder1.fit_transform(xtrain[categorical_cols])
        xtest[categorical_cols] = encoder1.transform(xtest[categorical_cols])
        code += f"xtrain[categorical_cols] = encoder1.fit_transform(xtrain[categorical_cols])    # Transforming xtrain\n\n"
        code += f"xtest[categorical_cols] = encoder1.transform(xtest[categorical_cols])    # Transforming xtest\n\n"

    if task == "Classification":
        label = LabelEncoder()
        ytrain  = label.fit_transform(ytrain)
        ytest = label.transform(ytest)

        scaler = StandardScaler()
        scaled_xtrain = scaler.fit_transform(xtrain)
        scaled_xtest = scaler.transform(xtest)
        code += f"# Standard Scaler to scale the xtrain and xtest\n\nscaler = StandardScaler()\n\nscaled_xtrain = scaler.fit_transform(xtrain)\n\nscaled_xtest = scaler.transform(xtest)\n\n"

        random_forest = RandomForestClassifier()
        random_forest.fit(scaled_xtrain , ytrain)
        random_forest_predict = random_forest.predict(scaled_xtest)
        random_forest_score = accuracy_score(ytest , random_forest_predict)
        random_forest_report = classification_report(ytest , random_forest_predict)
        code += f'''# Training Random Forest
random_forest = RandomForestClassifier()
random_forest.fit(scaled_xtrain , ytrain)
random_forest_predict = random_forest.predict(scaled_xtest)
random_forest_report = classification_report(ytest , random_forest_predict)
random_forest_score = accuracy_score(ytest , random_forest_predict)\n\n
'''


        gradient_boosting = GradientBoostingClassifier()
        gradient_boosting.fit(scaled_xtrain , ytrain)
        gradient_boosting_predict = gradient_boosting.predict(scaled_xtest)
        gradient_boostingt_score = accuracy_score(ytest , gradient_boosting_predict)
        gradient_boosting_report = classification_report(ytest , gradient_boosting_predict)
        code += f'''# Training Gradient Boosting
gradient_boosting = GradientBoostingClassifier()
gradient_boosting.fit(scaled_xtrain , ytrain)
gradient_boosting_predict = gradient_boosting.predict(scaled_xtest)
gradient_boosting_report = classification_report(ytest , gradient_boosting_predict)
gradient_boostingt_score = accuracy_score(ytest , gradient_boosting_predict)\n\n
'''
        
    else:
        scaler = StandardScaler()
        scaled_xtrain = scaler.fit_transform(xtrain)
        scaled_xtest = scaler.transform(xtest)
        code += f"# Standard Scaler to scale xtrain and xtest\nscaler = StandardScaler()\n\nscaled_xtrain = scaler.fit_transform(xtrain)\n\nscaled_xtest = scaler.transform(xtest)\n\n"

        random_forest = RandomForestRegressor()
        random_forest.fit(scaled_xtrain , ytrain)
        random_forest_predict = random_forest.predict(scaled_xtest)
        random_forest_score = r2_score(ytest , random_forest_predict)
        code += f'''# Training Random Forest
random_forest = RandomForestRegressor()
random_forest.fit(scaled_xtrain , ytrain)
random_forest_predict = random_forest.predict(scaled_xtest)
random_forest_score = r2_score(ytest , random_forest_predict)\n\n
'''


        gradient_boosting = GradientBoostingRegressor()
        gradient_boosting.fit(scaled_xtrain , ytrain)
        gradient_boosting_predict = gradient_boosting.predict(scaled_xtest)
        gradient_boostingt_score = r2_score(ytest , gradient_boosting_predict)
        code += f'''# Training Gradient Boosting
gradient_boosting = GradientBoostingRegressor()
gradient_boosting.fit(scaled_xtrain , ytrain)
gradient_boosting_predict = gradient_boosting.predict(scaled_xtest)
gradient_boosting_score = r2_score(ytest , gradient_boosting_predict)\n\n
'''


    return code




if __name__ == "__main__":
    try:
        data = pd.read_csv("C:\\Users\\Dell\\ALL PROJECTS\\HUB\\data\\external\\laptop_data.csv")
    except:
        print("Error")
    print(clean_data(data , "Price" , "Regression"))
