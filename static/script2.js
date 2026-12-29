document.addEventListener("DOMContentLoaded", function () {
  const speed = 20;
  const elementsToType = [
      { elementId: 'sqlCode', text: document.getElementById('sqlCode')?.innerText.trim(), descriptionId: 'sqlDesc', description: document.getElementById('sqlDesc')?.innerText.trim() },
      { elementId: 'pandasCode', text: document.getElementById('pandasCode')?.innerText.trim(), descriptionId: 'pandasDesc', description: document.getElementById('pandasDesc')?.innerText.trim() },
  ];

  elementsToType.forEach(item => {
      if (item.text && item.description) {
          typeWriter(item.elementId, item.text, item.descriptionId, item.description);
      }
  });

  function typeWriter(elementId, text, descriptionId, description) {
      const element = document.getElementById(elementId);
      const descElement = document.getElementById(descriptionId);

      element.innerHTML = ""; // Clear previous content
      descElement.innerHTML = ""; // Clear previous content

      let codeIndex = 0, descIndex = 0;

      function typeCode() {
          if (codeIndex < text.length) {
              element.innerHTML += text.charAt(codeIndex);
              codeIndex++;
          }

          if (descIndex < description.length) {
              descElement.innerHTML += description.charAt(descIndex);
              descIndex++;
          }

          if (codeIndex < text.length || descIndex < description.length) {
              setTimeout(typeCode, speed);
          }
      }

      typeCode();
  }

  // Chatbot popup toggle
  const chatbotIcon = document.getElementById('chatbotIcon');
  const chatbotPopup = document.getElementById('chatbotPopup');
  const closeBtn = document.getElementById('closeBtn');

  chatbotIcon.addEventListener('click', () => {
    chatbotPopup.style.display = 'block';
  });

  closeBtn.addEventListener('click', () => {
    chatbotPopup.style.display = 'none';
  });

  // Handling file upload and validation
  document.getElementById('searchButton').addEventListener('click', function(e) {
    e.preventDefault(); // Prevent form from reloading the page
    
    const fileInput = document.getElementById('fileInput');
    const searchInput = document.getElementById('searchInput').value;
    const uploadedFilesList = document.getElementById('uploadedFilesList');
    const errorMessage = document.getElementById('errorMessage');

    // Clear previous messages
    uploadedFilesList.innerHTML = '';
    errorMessage.innerHTML = '';

    // Check if files are uploaded
    if (fileInput.files.length === 0) {
      errorMessage.innerHTML = 'Please upload at least one file.';
      return;
    }

    // Display uploaded file names
    let filesHTML = '<ul>';
    for (let i = 0; i < fileInput.files.length; i++) {
      filesHTML += `<li>${fileInput.files[i].name}</li>`;
    }
    filesHTML += '</ul>';
    uploadedFilesList.innerHTML = filesHTML;

    const formData = new FormData();
    for (let i = 0; i < fileInput.files.length; i++) {
        formData.append('files', fileInput.files[i]); // Append files to formData
    }
    formData.append('query', searchInput); // Append the SQL query

    // Send the formData to the Flask backend
    fetch('/upload', {
        method: 'POST',
        body: formData
    })
    .then(response => {
      if (!response.ok) {
          throw new Error('Network response was not ok');
      }
      return response.text();
  })
  .then(data => {
      // Replace the current document body with the new HTML
      document.open();
      document.write(data);
      document.close();
  })
  .catch(error => {
      console.error('Error:', error);
  });
  });
});
