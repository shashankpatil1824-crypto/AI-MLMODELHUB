from flask import Flask, request, render_template, jsonify , redirect , url_for
import pandas as pd
from Sql_Pandas import sql, pandas, description
from Baseline import clean_data
from Baseline_NLP import nlp_data
from flask_mysqldb import MySQL
import MySQLdb.cursors
from ydata_profiling import ProfileReport
import subprocess
import time

# Start Streamlit App 1
subprocess.Popen(["streamlit", "run", "hyperparameter.py", "--server.port=8501"])

# Start Streamlit App 2
subprocess.Popen(["streamlit", "run", "deeplearning.py", "--server.port=8502"])

# Wait for Streamlit to start
time.sleep(3)


app = Flask(__name__)

app.config['MYSQL_HOST'] = 'localhost'
app.config['MYSQL_USER'] = 'root'
app.config['MYSQL_PASSWORD'] = 'admin'
app.config['MYSQL_DB'] = 'feedback_db'

mysql = MySQL(app)

@app.route('/')
def index():
    return render_template('mlmodelhub.html')

@app.route('/Model')
def Baseline_Model():
    return render_template('baseline.html')

@app.route('/sp')
def Sql_Pandas():
    return render_template('ajinkya.html')

@app.route('/tune')
def run_tuning():
    return redirect("http://localhost:8501", code=302)

@app.route('/deep')
def run_deep():
    return redirect("http://localhost:8502", code=302)

@app.route('/upload', methods=['POST'])
def upload_files():
    if 'files' not in request.files:
        return "No files part in the request"

    files = request.files.getlist('files')  # Retrieve uploaded files
    query = request.form.get('query')  # Retrieve SQL query
    print(f"Query: {query}")  # Debug print to check query

    if query == "":
         return render_template('ajinkya_2.html', sql_code="No Valid Query", pandas_code="No Valid Query", sql_d="No Valid Query", pandas_d="No Valid Query")



    dataframes = {}
    dfs = []

    for file in files:
        if file and file.filename != '':
            # Create a safe variable name
            var_name = file.filename.replace('.', '_').replace('-', '_').replace(' ', '_')
            
            # Check file type and read into a pandas DataFrame
            if file.filename.endswith('.csv'):
                df = pd.read_csv(file)
                dataframes[var_name] = df.columns.tolist()  # Convert to list for JSON compatibility
                dfs.append(df)
            elif file.filename.endswith(('.xls', '.xlsx')):
                df = pd.read_excel(file)
                dataframes[var_name] = df.columns.tolist()  # Convert to list for JSON compatibility
                dfs.append(df)

    # Process the SQL queries and Pandas transformations
    s = sql(dataframes, query)
    p = pandas(dataframes, query)


    sql_d = description(s)
    pandas_d = description(p) 

    # Ensure data is converted to JSON-compatible formats
    sql_code = str(s) # Convert SQL result to string
    pandas_code = str(p)  # Convert Pandas result to string

    # pandas_code = pandas_code[0:pandas_code.find("result")]
   

    # Redirect to ajinkya_2.html after processing
    return render_template('ajinkya_2.html', sql_code=sql_code, pandas_code=pandas_code, sql_d=sql_d, pandas_d=pandas_d)

@app.route('/baseline', methods=['POST'])
def baseline():
    file = request.files['file']
    task = request.form['task']
    target = request.form['target']
    nlp = request.form['nlp']

    if file and file.filename.endswith('.csv'):
        data = pd.read_csv(file)
    flag = True
    graph_files = []

    if nlp == "no":
        code = clean_data(data=data, target=target, task=task)
        profile = ProfileReport(data, explorative=True)
        profile_path = "static/profile_report.html"
        profile.to_file(profile_path)
    else:
        code , graph_files = nlp_data(data, target)  # Save graphs
        flag = False

    return render_template("Baseline2.html", code=code, profile_url=profile_path if flag else None, graph_files=graph_files)

@app.route('/submit-feedback', methods=['POST'])
def submit_feedback():
    name = request.form['name']
    email = request.form['email']
    feedback = request.form['feedback']

    cursor = mysql.connection.cursor()
    cursor.execute('INSERT INTO feedbacks (name, email, feedback) VALUES (%s, %s, %s)', (name, email, feedback))
    mysql.connection.commit()
    cursor.close()

    return redirect(url_for('index'))

if __name__ == "__main__":
    app.run(debug=False)
