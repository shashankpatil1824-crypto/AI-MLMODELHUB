document.getElementById('searchButton').addEventListener('click', function() {
    const fileInput = document.getElementById('fileInput');
    const formData = new FormData();
  
    for (let i = 0; i < fileInput.files.length; i++) {
        formData.append('files', fileInput.files[i]);
    }
  
    fetch('/upload', {
        method: 'POST',
        body: formData
    })
    .then(response => response.json())
    .then(data => {
        console.log("SQL Query:", data.sql_query);
        console.log("Pandas Query:", data.pandas_query);
        console.log("Description:", data.description);
        // Update the UI with the results
    })
    .catch(error => {
        console.error("Error uploading files:", error);
    });
  });
  