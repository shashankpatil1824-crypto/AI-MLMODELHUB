from dotenv import load_dotenv
import os
from pandasai import SmartDatalake
import google.generativeai as genai


load_dotenv()

genai.configure(api_key = os.getenv("GOOGLE_API_KEY"))
os.environ['PANDASAI_API_KEY'] = os.getenv("PANDASAI_API_KEY")

def sql(dataframes , question):

    def get_Gemini(question , prompt):
        model = genai.GenerativeModel('gemini-pro')
        response = model.generate_content([prompt , question])
        return response.text
    
    
    prompt = f"""
    You are a powerful language model capable of converting natural language queries into Advanced SQL statements.

    I have several DataFrames loaded.
    The dictionary for your reference is : {dataframes}

    If any required columns (like 'department') are not present in the DataFrames, you must return 'No Sufficient Information'. 

    If necessary, you may need to join two or more DataFrames to answer the query. Assume the necessary relationships between them.

    Please generate the SQL query that corresponds to this request, assuming the appropriate DataFrame structure and column names based on common conventions.

    The SQL code should not have ``` at the beginning or end and should not include the word 'SQL' in the output.
    """


    return get_Gemini(question  , prompt)


def Pandas(dfs , question):
    lake = SmartDatalake(dfs)
    lake.chat(question)
    return lake.last_code_executed


def description(s , p):
    def get_Gemini(question , prompt):
        model = genai.GenerativeModel('gemini-pro')
        response = model.generate_content([prompt , question])
        return response.text

    prompt = f"""
    You are a great explainer of pandas and sql queries. 

    You will be given queries in sql and pandas you have to give the description of each query that how it works.

    For Example:
        Sql : select count(*) from student -> description: The query gives the total count of rows in the table student. Count is a function in sql which helps us to do counting.
        Pandas : df.groupby('Company') -> description: The code groups the dataframe on the basis of column Company. groupby is a keyword in pandas which helps us to group on the basis on any column.
    This is just an example you can explain in more detail and concise way.

    Sql and Pandas queries are as follows:
    Sql: {s}
    Pandas: {p}
    
    """
    return get_Gemini(prompt=prompt , question="Give the description of Sql and Pandas Queries.")


if __name__ == "__main__":
    print(description("select name , max(price) from laptop group by company" , "df.groupby('company')"))
