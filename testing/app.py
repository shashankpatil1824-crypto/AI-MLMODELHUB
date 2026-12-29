from flask import Flask, request, render_template
import pandas as pd
from Sql_Pandas import sql , Pandas , description
from Baseline import baseline

app = Flask(__name__)

@app.route('/')
def index():
    return render_template('upload.html')

@app.route('/upload', methods=['POST'])
def upload_files():
    dataframes = {}
    dfs = []
    
    # Ensure files were uploaded
    if 'files' not in request.files:
        return "No files part in the request"

    files = request.files.getlist('files')  # Get the list of uploaded files

    # Dynamically create variables for each DataFrame
    for file in files:
        if file and file.filename != '':
            # Remove any special characters from filename for safe variable names
            var_name = file.filename.replace('.', '_').replace('-', '_').replace(' ', '_')

            # Check file type and read it into a pandas DataFrame
            if file.filename.endswith('.csv'):
                # Read CSV file directly from the file object and assign it to a variable
                globals()[var_name] = pd.read_csv(file)
                dataframes[var_name] = globals()[var_name].columns
                dfs.append(globals()[var_name])
            elif file.filename.endswith(('.xls', '.xlsx')):
                # Read Excel file directly from the file object and assign it to a variable
                globals()[var_name] = pd.read_excel(file)
                dataframes[var_name] = globals()[var_name].columns
                dfs.append(globals()[var_name])

    s = sql(dataframes , "Give the costliest laptop company wise.")
    p = Pandas(dfs ,  "Give the costliest laptop company wise.")
    print(s)
    print(p)
    print(description(s=s , p=p))
            

    return "Files uploaded and converted into DataFrames with unique names successfully"


if __name__ == '__main__':
    app.run(debug=True)
