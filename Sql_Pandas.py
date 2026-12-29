from dotenv import load_dotenv
import os
from pandasai import SmartDatalake
import google.generativeai as genai


load_dotenv()

genai.configure(api_key = os.getenv("GOOGLE_API_KEY"))
os.environ['PANDASAI_API_KEY'] = os.getenv("PANDASAI_API_KEY")

def sql(dataframes , question):

    def get_Gemini(question, prompt):
        model = genai.GenerativeModel("gemini-2.0-flash")    # Use the correct model
        response = model.generate_content(
            [prompt, question],
            generation_config={
                "temperature": 0.7,
                "top_p": 1,
                "top_k": 1,
                "max_output_tokens": 2048,
            }
        )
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


# def Pandas(dfs , question):
#     lake = SmartDatalake(dfs)
#     lake.chat(question)
#     return lake.last_code_executed

def pandas(dataframes , question):

    def get_Gemini(question, prompt):
        model = genai.GenerativeModel("gemini-2.0-flash")   # Use the correct model
        response = model.generate_content(
            [prompt, question],
            generation_config={
                "temperature": 0.7,
                "top_p": 1,
                "top_k": 1,
                "max_output_tokens": 2048,
            }
        )
        return response.text
    
    prompt = f"""
    You are a powerful language model capable of converting natural language queries into Advanced pandas statements.

    I have several DataFrames loaded.
    The dictionary for your reference is : {dataframes}

    If any required columns (like 'department') are not present in the DataFrames, you must return 'No Sufficient Information'. 

    If necessary, you may need to join two or more DataFrames to answer the query. Assume the necessary relationships between them.

    Please generate the Pandas query that corresponds to this request, assuming the appropriate DataFrame structure and column names based on common conventions.

    The Pandas code should not have ``` at the beginning or end and should not include the word 'Pandas' in the output.
    """

    return get_Gemini(question  , prompt)


def description(query):
    def get_Gemini(question, prompt):
        model = genai.GenerativeModel("gemini-2.0-flash")  # Use the correct model
        response = model.generate_content(
            [prompt, question],
            generation_config={
                "temperature": 0.7,
                "top_p": 1,
                "top_k": 1,
                "max_output_tokens": 2048,
            }
        )
        return response.text

    prompt = f"""
    Give the description of the following query in just 5 lines paragraph.
    Query is : {query}
    
    """
    return get_Gemini(prompt=prompt , question="Give the description of the following query")


if __name__ == "__main__":
    print(description("select name , max(price) from laptop group by company" , "df.groupby('company')"))
