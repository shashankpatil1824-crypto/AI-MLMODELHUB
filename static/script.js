document.addEventListener("DOMContentLoaded", function() {
  const text = "Bridging the gap between SQL queries and Pandas-based code blocks.";
  let index = 0;
  const speed = 100;
  const animatedText = document.getElementById("animatedText");

  function typeWriter() {
    if (index < text.length) {
      animatedText.innerHTML += text.charAt(index);
      index++;
      setTimeout(typeWriter, speed);
    } else {
      setTimeout(() => {
        animatedText.innerHTML = "";
        index = 0;
        typeWriter();
      }, 2000); // Restart after 2 seconds
    }
  }

  typeWriter();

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
