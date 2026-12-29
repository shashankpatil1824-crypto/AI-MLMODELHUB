document.addEventListener("DOMContentLoaded", function() {
    const text = "Automating the Baseline Model Creation";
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
  
    // Form validation
    const form = document.getElementById('baselineForm');
  
    form.addEventListener('submit', function(event) {
      const fileInput = document.getElementById('fileInput');
      const task = document.getElementById('task');
      const target = document.getElementById('target');
      const nlp = document.getElementById('nlp');
  
      if (!fileInput.value || !task.value || !target.value || !nlp.value) {
        alert('Please fill out all fields.');
        event.preventDefault();
      }
    });
  });
  